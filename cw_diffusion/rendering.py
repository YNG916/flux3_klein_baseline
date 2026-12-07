"""Anisotropic Gaussian alpha compositing. CUDA uses pinned gsplat, CPU is a numerical oracle."""

from dataclasses import dataclass
import torch
from .geometry import quaternion_matrix, transform


@dataclass
class GaussianWorld:
    means: torch.Tensor
    quats: torch.Tensor
    scales: torch.Tensor
    opacity: torch.Tensor
    features: torch.Tensor
    object_index: torch.Tensor


@dataclass
class SplatCorrespondence:
    """Foreground alpha-compositing weights before per-pixel normalization."""

    camera: torch.Tensor
    pixel: torch.Tensor
    gaussian: torch.Tensor
    weight: torch.Tensor

    def lift(self, values, n_gaussians):
        """[V,P,C] -> [V,N,C] without materializing Gaussian-by-pixel features."""
        n_views, n_pixels, channels = values.shape
        matrix = torch.sparse_coo_tensor(
            torch.stack(
                (
                    self.camera * n_gaussians + self.gaussian,
                    self.camera * n_pixels + self.pixel,
                )
            ),
            self.weight,
            (n_views * n_gaussians, n_views * n_pixels),
        ).coalesce()
        return torch.sparse.mm(matrix, values.reshape(-1, channels)).reshape(
            n_views, n_gaussians, channels
        )


@dataclass
class Render:
    features: torch.Tensor  # [V,C,H,W], normalized conditional on coverage
    depth: torch.Tensor  # expected CV z, not ray length
    alpha: torch.Tensor
    correspondence: SplatCorrespondence | None = None


@torch.no_grad()
def _cuda_correspondence(meta):
    """Use exactly the rasterizer's accepted ray intersections and depth order."""
    from gsplat import rasterize_to_indices_in_range

    width, height, tile = (meta[k] for k in ("width", "height", "tile_size"))
    means, conics, opacity = (
        meta[k].detach() for k in ("means2d", "conics", "opacities")
    )
    n_views = means.shape[0]
    gaussian, pixel, camera = rasterize_to_indices_in_range(
        0,
        len(meta["flatten_ids"]) // (tile * tile) + 1,
        means.new_ones((n_views, height, width)),
        means,
        conics,
        opacity,
        width,
        height,
        tile,
        meta["isect_offsets"],
        meta["flatten_ids"],
    )
    if not gaussian.numel():
        return SplatCorrespondence(camera, pixel, gaussian, means.new_empty(0))
    ray = camera * (height * width) + pixel
    order = ray.argsort(stable=True)
    camera, pixel, gaussian, ray = (x[order] for x in (camera, pixel, gaussian, ray))
    coords = torch.stack((pixel % width, pixel // width), -1) + 0.5
    dx, dy = (coords - means[camera, gaussian]).unbind(-1)
    a, b, c = conics[camera, gaussian].unbind(-1)
    exponent = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
    alpha = (opacity[camera, gaussian] * (-exponent).exp()).clamp_max(0.999)
    # Within each ray the CUDA kernel emits front-to-back in the tile's sorted order.
    # FP64 prefix avoids cross-ray cancellation when subtracting segment prefixes.
    prefix = torch.cat(
        (
            alpha.new_zeros(1, dtype=torch.float64),
            torch.log1p(-alpha.double()).cumsum(0),
        )
    )[:-1]
    i = torch.arange(len(ray), device=ray.device)
    first = torch.cat((torch.ones_like(ray[:1], dtype=torch.bool), ray[1:] != ray[:-1]))
    start = torch.where(first, i, 0).cummax(0).values
    weight = ((prefix - prefix[start]).exp() * alpha).float()
    return SplatCorrespondence(camera, pixel, gaussian, weight)


def render(
    world,
    K,
    c2w,
    height,
    width,
    backend="gsplat",
    near=0.1,
    far=15.0,
    *,
    correspondence=False,
):
    if backend == "gsplat":
        if world.means.device.type != "cuda":
            raise ValueError(
                "Production gsplat requires CUDA; CPU tests explicitly request reference"
            )
        try:
            from gsplat import rasterization
        except ImportError as e:
            raise RuntimeError(
                "Install pinned requirements-cw.txt in the separate CW environment"
            ) from e
        out, alpha, meta = rasterization(
            means=world.means.float(),
            quats=world.quats.float(),
            scales=world.scales.float(),
            opacities=world.opacity.float(),
            colors=world.features.float(),
            viewmats=torch.linalg.inv(c2w).float(),
            Ks=K.float(),
            width=width,
            height=height,
            near_plane=near,
            far_plane=far,
            render_mode="RGB+ED",
            packed=not correspondence,
            rasterize_mode="classic",
            channel_chunk=32,
        )
        a = alpha.permute(0, 3, 1, 2)
        return Render(
            out[..., :-1].permute(0, 3, 1, 2) / a.clamp_min(1e-6),
            out[..., -1][:, None],
            a,
            _cuda_correspondence(meta) if correspondence else None,
        )
    if backend != "reference":
        raise ValueError("Unknown renderer")
    if world.means.is_cuda:
        raise ValueError(
            "Reference renderer is a CPU test oracle, not a training fallback"
        )
    outputs = []
    depths = []
    alphas = []
    interactions = []
    R = quaternion_matrix(world.quats)
    cov = R @ torch.diag_embed(world.scales.square()) @ R.transpose(-1, -2)
    y, x = torch.meshgrid(
        torch.arange(height, device=K.device, dtype=K.dtype) + 0.5,
        torch.arange(width, device=K.device, dtype=K.dtype) + 0.5,
        indexing="ij",
    )
    pixels = torch.stack((x, y), -1)
    for camera, (k, t) in enumerate(zip(K, c2w)):
        view = torch.linalg.inv(t)
        means = transform(world.means, view)
        z = means[:, 2]
        uv = (means @ k.T)[:, :2] / z[:, None].clamp_min(1e-6)
        fx, fy = k[0, 0], k[1, 1]
        zz = z.clamp_min(1e-6)
        # Match gsplat's perspective Jacobian FOV clamp; off-axis means must not explode their covariance.
        xx = (means[:, 0] / zz).clamp(
            -1.3 * width / (2 * fx), 1.3 * width / (2 * fx)
        ) * zz
        yy = (means[:, 1] / zz).clamp(
            -1.3 * height / (2 * fy), 1.3 * height / (2 * fy)
        ) * zz
        J = torch.stack(
            (
                fx / zz,
                torch.zeros_like(z),
                -fx * xx / zz.square(),
                torch.zeros_like(z),
                fy / zz,
                -fy * yy / zz.square(),
            ),
            -1,
        ).reshape(-1, 2, 3)
        camera_cov = view[:3, :3][None] @ cov @ view[:3, :3].T[None]
        projected = J @ camera_cov @ J.transpose(-1, -2) + 0.3 * torch.eye(
            2, device=K.device, dtype=K.dtype
        )
        delta = pixels[None] - uv[:, None, None]
        exponent = torch.einsum(
            "nhwi,nij,nhwj->nhw", delta, torch.linalg.inv(projected), delta
        )
        a = world.opacity[:, None, None] * torch.exp(-0.5 * exponent)
        a = a * ((z > near) & (z < far))[:, None, None]
        a = a.clamp(0, 0.999)
        # Match gsplat 1.5.3's rasterizer: discard sub-byte contributions.
        # Without this, normalizing tiny coverage magnifies harmless tail differences.
        a = torch.where(a >= 1 / 255, a, torch.zeros_like(a))
        order = z.argsort()
        a = a[order]
        trans = torch.cumprod(torch.cat((torch.ones_like(a[:1]), 1 - a + 1e-10), 0), 0)[
            :-1
        ]
        # CUDA terminates before accepting a contribution that crosses this threshold.
        weight = a * trans * (trans * (1 - a) > 1e-4)
        alpha = weight.sum(0)
        den = alpha.clamp_min(1e-6)
        outputs.append(torch.einsum("nhw,nc->chw", weight, world.features[order]) / den)
        depths.append((weight * z[order, None, None]).sum(0) / den)
        alphas.append(alpha)
        if correspondence:
            index, y_idx, x_idx = weight.detach().nonzero(as_tuple=True)
            interactions.append(
                SplatCorrespondence(
                    torch.full_like(index, camera),
                    y_idx * width + x_idx,
                    order[index],
                    weight.detach()[index, y_idx, x_idx],
                )
            )
    sparse = (
        SplatCorrespondence(
            *(
                torch.cat([getattr(m, k) for m in interactions])
                for k in SplatCorrespondence.__dataclass_fields__
            )
        )
        if correspondence
        else None
    )
    return Render(
        torch.stack(outputs),
        torch.stack(depths)[:, None],
        torch.stack(alphas)[:, None],
        sparse,
    )
