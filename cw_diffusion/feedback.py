"""Read a shared world snapshot, then fuse calibrated observations into its successor."""

from dataclasses import replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from .geometry import pixel_rays
from .mvs import NoiseAwareMVS
from .rendering import render


def bound_rms(value, limit):
    """Project each vector onto a finite RMS ball without changing its direction."""
    norm = value.norm(dim=-1, keepdim=True) / math.sqrt(value.shape[-1])
    return value * (limit / norm.clamp_min(1e-8)).clamp_max(1)


def geometry_displacement(c2w, residual, support, ridge):
    """Solve all observing camera-axis depth constraints with positive ridge."""
    axes = c2w[:, :3, 2]
    gram = torch.einsum("vn,vi,vj->nij", support, axes, axes)
    rhs = torch.einsum("vn,vn,vi->ni", support, residual, axes)
    ridge_eye = torch.eye(3, dtype=rhs.dtype, device=rhs.device) * ridge
    return torch.linalg.solve_ex(gram + ridge_eye, rhs.unsqueeze(-1)).result.squeeze(-1)


class SharedWorldUpdater(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.feature_dim
        self.query = nn.Linear(d, 32, bias=False)
        self.key = nn.Linear(d + 6, 32, bias=False)
        self.candidate = nn.Sequential(
            nn.Linear(2 * d + 3, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.gate = nn.Sequential(nn.Linear(2 * d + 3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.geometry_gate = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.mvs = NoiseAwareMVS(cfg)
        nn.init.zeros_(self.candidate[-1].weight)
        nn.init.zeros_(self.candidate[-1].bias)

    def forward(
        self,
        state,
        features,
        prior,
        K,
        c2w,
        sigma,
        write_views,
        refine_geometry,
        *,
        enable_appearance=True,
    ):
        world = state.geometry
        v, d, h, w = features.shape
        selected = torch.as_tensor(
            write_views, device=features.device, dtype=torch.long
        )
        source = features.index_select(0, selected)
        prior_confidence = prior.features[:, d : d + 1]
        if refine_geometry and len(write_views) >= 2:
            depth, geo_conf, _ = self.mvs(
                source,
                K[selected],
                c2w[selected],
                prior.depth[selected],
                prior.alpha[selected],
                sigma,
                prior_confidence[selected],
            )
            residual = (depth.detach() - prior.depth[selected]).clamp(-1, 1)
            confidence = geo_conf * (prior.alpha[selected].detach() > 0.05)
        else:
            depth = prior.depth[selected]
            geo_conf = torch.zeros_like(depth)
            residual = torch.zeros_like(depth)
            confidence = geo_conf

        # All observation channels share the same sparse alpha-compositing operator.
        # There is no view-to-view appearance gate based on MVS support.
        confidence_pixels = prior.alpha[selected].detach().sqrt()
        observation = F.normalize(source, dim=1) * math.sqrt(d)
        wanted = torch.cat(
            (
                observation * confidence_pixels,
                confidence_pixels,
                residual * confidence,
                confidence,
            ),
            dim=1,
        )
        evidence_pixels = features.new_zeros(v, d + 3, h, w).index_copy(
            0, selected, wanted
        )
        lifted = prior.correspondence.lift(
            evidence_pixels.flatten(2).transpose(1, 2), len(world.means)
        ).index_select(0, selected)
        weight = lifted[..., d]
        per_view = lifted[..., :d] / weight[..., None].clamp_min(1e-6)
        geometry_weight = lifted[..., d + 2]
        depth_delta = lifted[..., d + 1] / geometry_weight.clamp_min(1e-6)
        support = -torch.expm1(-weight)
        total_support = support.sum(0)
        direction = F.normalize(c2w[selected, :3, 3][:, None] - world.means, dim=-1)
        app_conf = state.appearance_confidence
        if app_conf is None:
            app_conf = torch.zeros_like(state.confidence)
        view_evidence = torch.cat(
            (
                direction,
                support[..., None],
                (-torch.expm1(-geometry_weight))[..., None],
                torch.ones_like(support[..., None]) * (1 - sigma),
            ),
            dim=-1,
        )
        keys = self.key(torch.cat((per_view, view_evidence), -1))
        query = self.query(F.layer_norm(world.features, (d,)))
        score = (keys * query[None]).sum(-1) / math.sqrt(keys.shape[-1])
        score = (score + support.clamp_min(1e-8).log()).masked_fill(weight <= 0, -1e4)
        attention = score.softmax(dim=0) * (weight > 0)
        pooled = (attention[..., None] * per_view).sum(0)
        evidence = torch.stack(
            (
                total_support.clamp_max(1),
                app_conf,
                torch.ones_like(app_conf) * (1 - sigma),
            ),
            dim=-1,
        )
        x = torch.cat((F.layer_norm(world.features, (d,)), pooled, evidence), -1)
        radius = self.cfg.memory_residual_rms * (
            state.base_features.detach().norm(dim=-1, keepdim=True) / math.sqrt(d)
        ).clamp_min(0.1)
        candidate = bound_rms(self.candidate(x), radius)
        gate = self.gate(x).sigmoid() * evidence[:, :1] * (1 - sigma)
        previous = world.features - state.base_features
        memory = state.base_features + bound_rms(
            torch.lerp(previous, candidate, gate), radius
        )
        app_conf = torch.lerp(app_conf, evidence[:, 0], gate[:, 0])
        if not enable_appearance:
            memory = world.features
            app_conf = state.appearance_confidence
        means = world.means
        geo_prior = state.confidence
        if refine_geometry and len(write_views) >= 2:
            geometric_support = -torch.expm1(-geometry_weight)
            move = geometry_displacement(
                c2w[selected], depth_delta, geometric_support, self.cfg.geometry_ridge
            )
            support_sum = geometric_support.sum(0).clamp_max(1)
            geo_gate = self.geometry_gate(
                torch.stack(
                    (
                        support_sum,
                        geo_prior,
                        depth_delta.abs().mean(0),
                        torch.ones_like(geo_prior) * (1 - sigma),
                    ),
                    -1,
                )
            ).sigmoid()
            geo_gate = geo_gate * support_sum[:, None] * (1 - sigma).square()
            limit = self.cfg.geometry_step_fraction * world.scales.mean(
                -1, keepdim=True
            )
            proposed = torch.tanh(move / limit.clamp_min(1e-4)) * limit
            # Known robot poses are task inputs. Keep their support at that pose.
            fixed = world.object_index >= self.cfg.object_queries
            means = torch.where(fixed[:, None], means, means + geo_gate * proposed)
            delta = means - state.prior_means
            means = state.prior_means + delta.clamp(-4 * limit, 4 * limit)
            geo_prior = torch.lerp(geo_prior, support_sum, 0.1 * geo_gate[:, 0])
        updated = replace(
            state,
            geometry=replace(world, means=means, features=memory),
            confidence=geo_prior,
            appearance_confidence=app_conf,
            age=state.age + 1,
        )
        return (
            updated,
            features.new_zeros(v, 1, h, w).index_copy(0, selected, depth),
            features.new_zeros(v, 1, h, w).index_copy(0, selected, geo_conf),
        )


class CanonicalFeedback(nn.Module):
    """Block-specific noise-conditioned observation/read adapters, shared world update."""

    def __init__(self, cfg, dit_hidden):
        super().__init__()
        self.cfg = cfg
        d = cfg.feature_dim
        self.heads = 8
        self.extract = nn.Sequential(nn.LayerNorm(dit_hidden), nn.Linear(dit_hidden, d))
        self.noise_condition = nn.Sequential(
            nn.Linear(2, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * d)
        )
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d + 4, d)
        self.v = nn.Linear(d + 4, d, bias=False)  # all-zero null value is exact
        self.out = nn.Linear(d, dit_hidden, bias=False)
        nn.init.zeros_(self.out.weight)
        self.read_gate = nn.Sequential(nn.Linear(d + 5, d), nn.SiLU(), nn.Linear(d, 1))
        self.view_residual = nn.Sequential(
            nn.Linear(d + 3, d), nn.SiLU(), nn.Linear(d, d)
        )
        nn.init.zeros_(self.view_residual[-1].weight)
        nn.init.zeros_(self.view_residual[-1].bias)

    def forward(
        self,
        target_tokens,
        state,
        K,
        c2w,
        hw,
        sigma,
        updater,
        write_views=None,
        refine_geometry=False,
        *,
        enable_read=True,
        enable_appearance=True,
    ):
        v, n, _ = target_tokens.shape
        h, w = hw
        d = self.cfg.feature_dim
        if v < 1 or n != h * w:
            raise ValueError("Expected synchronous camera token grids")
        if write_views is None:
            write_views = tuple(range(v))
        if len(set(write_views)) != len(write_views) or any(
            x < 0 or x >= v for x in write_views
        ):
            raise ValueError("Expected unique observation camera indices")
        update_world = bool(write_views) and (
            enable_appearance or (refine_geometry and len(write_views) >= 2)
        )
        embedding = self.extract(target_tokens.float())
        scale, bias = self.noise_condition(torch.stack((sigma, 1 - sigma))).chunk(2)
        query = F.layer_norm(embedding * (1 + 0.1 * scale.tanh()) + 0.1 * bias, (d,))
        features = query.transpose(1, 2).reshape(v, d, h, w)
        app_conf = state.appearance_confidence
        if app_conf is None:
            app_conf = torch.zeros_like(state.confidence)
        visual = replace(
            state.geometry,
            features=torch.cat(
                (state.geometry.features, state.confidence[:, None], app_conf[:, None]),
                -1,
            ),
        )
        prior = render(
            visual,
            K,
            c2w,
            h,
            w,
            self.cfg.render_backend,
            self.cfg.near,
            self.cfg.far,
            correspondence=update_world,
        )
        invariant = prior.features[:, :d]
        view_ray = F.normalize(torch.stack([pixel_rays(k, h, w) for k in K]), dim=-1)
        view_ray = torch.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], view_ray)
        world_tokens = invariant.permute(0, 2, 3, 1)
        view = 0.1 * self.view_residual(torch.cat((world_tokens, view_ray), -1)).tanh()
        spatial = (
            torch.cat(
                (prior.depth / self.cfg.far, prior.alpha, prior.features[:, d:]), dim=1
            )
            .flatten(2)
            .transpose(1, 2)
        )
        source = torch.cat(((world_tokens + view).reshape(v, n, d), spatial), dim=-1)
        source = torch.cat((source, source.new_zeros(v, 1, d + 4)), dim=1)

        def split(x):
            return x.reshape(v, -1, self.heads, d // self.heads).transpose(1, 2)

        q, k, value = split(self.q(query)), split(self.k(source)), split(self.v(source))
        yy, xx = torch.meshgrid(
            torch.arange(h, device=q.device),
            torch.arange(w, device=q.device),
            indexing="ij",
        )
        xy = torch.stack((xx, yy), -1).reshape(n, 2).float()
        bias = F.pad(-torch.cdist(xy, xy).square() / 8, (0, 1), value=0)[None, None]
        coverage = F.pad(spatial[..., 1], (0, 1), value=1) > 1e-5
        bias = bias.masked_fill(~coverage[:, None, None], float("-inf"))
        attended = (
            F.scaled_dot_product_attention(q, k, value, attn_mask=bias)
            .transpose(1, 2)
            .reshape(v, n, d)
        )
        gate = (
            self.read_gate(
                torch.cat(
                    (query, spatial, torch.ones_like(query[..., :1]) * (1 - sigma)),
                    dim=-1,
                )
            ).sigmoid()
            * spatial[..., 1:2]
        )
        limit = self.cfg.read_residual_fraction * (
            target_tokens.detach().float().norm(dim=-1, keepdim=True)
            / math.sqrt(target_tokens.shape[-1])
        )
        residual = bound_rms(self.out(attended) * gate, limit)
        if not enable_read:
            residual = torch.zeros_like(residual)
        output = target_tokens + residual.to(target_tokens)
        if update_world:
            updated, depth, geo_conf = updater(
                state,
                features,
                prior,
                K,
                c2w,
                sigma,
                write_views,
                refine_geometry,
                enable_appearance=enable_appearance,
            )
        else:
            updated, depth = state, prior.depth
            geo_conf = torch.zeros_like(depth)
        observation_rms = (limit / self.cfg.read_residual_fraction).clamp_min(1e-8)
        return (
            output,
            updated,
            {
                "features": features,
                "shared_features": invariant,
                "depth": depth,
                "alpha": prior.alpha,
                "render_depth": prior.depth,
                "mvs_confidence": geo_conf,
                "max_effective_read_ratio": (
                    (output.detach().float() - target_tokens.detach().float())
                    .square()
                    .mean(-1, keepdim=True)
                    .sqrt()
                    / observation_rms
                ).amax()
                if not self.training
                else None,
                "max_read_ratio": (
                    residual.detach().norm(dim=-1, keepdim=True)
                    * self.cfg.read_residual_fraction
                    / (limit * math.sqrt(residual.shape[-1])).clamp_min(1e-8)
                ).amax(),
            },
        )
