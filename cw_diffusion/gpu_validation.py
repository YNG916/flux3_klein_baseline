"""Explicit pretrained GPU acceptance; no optimizer training trajectory is created."""

from pathlib import Path
import json, time
import torch
from .config import WorldConfig
from .data import CanonicalDataset
from .system import CanonicalSystem
from .workflow import move, load_teacher
from .checkpoint import source_identity, environment_identity
from flux_mvwd.common import read_json, file_hash, write_json


def validate_renderer(device):
    """Numerical and gradient agreement with the CPU oracle at covered pixels."""
    from .rendering import GaussianWorld, render

    K = torch.tensor([[[20.0, 0, 10], [0, 20.0, 8], [0, 0, 1.0]]])
    T = torch.eye(4)[None]
    values = [
        torch.tensor([[-0.1, 0.1, 2.0], [0.2, -0.1, 3.0]]),
        torch.tensor([[1.0, 0.2, -0.1, 0.3], [1.0, -0.1, 0.3, -0.2]]),
        torch.tensor([[0.18, 0.10, 0.14], [0.12, 0.2, 0.16]]),
        torch.tensor([0.6, 0.35]),
        torch.randn(2, 8, generator=torch.Generator().manual_seed(113)),
    ]
    values = [v.requires_grad_() for v in values]
    cuda_values = [v.detach().to(device).requires_grad_() for v in values]
    reference = render(
        GaussianWorld(*values, torch.arange(2)), K, T, 16, 20, "reference"
    )
    actual = render(
        GaussianWorld(*cuda_values, torch.arange(2, device=device)),
        K.to(device),
        T.to(device),
        16,
        20,
        "gsplat",
        correspondence=True,
    )
    sparse = actual.correspondence
    sums = torch.zeros_like(actual.alpha.flatten()).index_add(
        0, sparse.pixel, sparse.weight
    )
    torch.testing.assert_close(sums, actual.alpha.flatten(), atol=2e-5, rtol=2e-5)
    combined = (
        cuda_values[-1]
        .detach()
        .new_zeros(16 * 20, 8)
        .index_add(
            0,
            sparse.pixel,
            sparse.weight[:, None] * cuda_values[-1].detach()[sparse.gaussian],
        )
    )
    torch.testing.assert_close(
        combined, (actual.features * actual.alpha).flatten(2)[0].T, atol=2e-5, rtol=2e-5
    )
    observations = cuda_values[-1].new_ones(1, 16 * 20, 4, requires_grad=True)
    lifted = sparse.lift(observations, 2)
    lifted.sum().backward()
    torch.testing.assert_close(observations.grad[0, :, 0], sums, atol=2e-5, rtol=2e-5)
    mask = actual.alpha.detach().cpu() > 0.05
    if not mask.any():
        raise AssertionError("Gaussian oracle has no covered pixels")
    errors = {}
    for key in ("alpha", "depth", "features"):
        a, b = getattr(actual, key).detach().cpu(), getattr(reference, key).detach()
        selected = mask.expand_as(a)
        torch.testing.assert_close(a[selected], b[selected], atol=2e-5, rtol=2e-5)
        errors[key] = float((a - b)[selected].abs().max())

    def objective(r):
        return (
            (r.features.square() * r.alpha).mean()
            + (r.depth * r.alpha).mean()
            + r.alpha.square().mean()
        )

    objective(reference).backward()
    objective(actual).backward()
    gradients = {}
    for name, a, b in zip(
        ("means", "quats", "scales", "opacity", "features"), cuda_values, values
    ):
        if a.grad is None or not torch.isfinite(a.grad).all() or not a.grad.norm() > 0:
            raise AssertionError("Invalid Gaussian gradient: " + name)
        torch.testing.assert_close(a.grad.cpu(), b.grad, atol=1e-5, rtol=1e-3)
        gradients[name] = {
            "norm": float(a.grad.norm()),
            "max_cpu_difference": float((a.grad.cpu() - b.grad).abs().max()),
        }
    return {
        "complete": True,
        "max_absolute_errors": errors,
        "gradients": gradients,
        "sparse_render_alpha_and_feature_parity": True,
        "sparse_write_observation_gradient": True,
        "comparison_support": "alpha > .05; matching CUDA alpha cutoff and transmittance termination",
    }


@torch.no_grad()
def validate_dense_renderer(device):
    from .rendering import GaussianWorld, render

    n = 51_552
    v, h, w, channels = 3, 16, 28, 8
    rng = torch.Generator(device=device).manual_seed(311)
    means = torch.rand(n, 3, generator=rng, device=device)
    means[:, :2] = (means[:, :2] - 0.5) * 7
    means[:, 2] = 0.9 + means[:, 2] * 8
    # Foreground sheets cause early transmittance termination on occupied rays.
    means[: n // 4, :2] *= 0.2
    means[: n // 4, 2] = 0.9 + (means[: n // 4, 2] - 0.9) * 0.15
    quats = torch.randn(n, 4, generator=rng, device=device)
    scales = torch.rand(n, 3, generator=rng, device=device) * 0.14 + 0.035
    opacity = torch.rand(n, generator=rng, device=device) * 0.75 + 0.05
    features = torch.randn(n, channels, generator=rng, device=device)
    world = GaussianWorld(
        means, quats, scales, opacity, features, torch.arange(n, device=device)
    )
    K = torch.tensor(
        [[19.0, 0, w / 2], [0, 18.0, h / 2], [0, 0, 1.0]], device=device
    ).expand(v, -1, -1)
    cameras = torch.eye(4, device=device).repeat(v, 1, 1)
    cameras[1, 0, 3] = 0.5
    cameras[2, 1, 3] = -0.5
    raster = render(world, K.contiguous(), cameras, h, w, "gsplat", correspondence=True)
    links = raster.correspondence
    rays = links.camera * (h * w) + links.pixel
    z = means[links.gaussian, 2]
    packed = torch.cat(
        (features[links.gaussian], z[:, None], torch.ones_like(z[:, None])), -1
    )
    reconstructed = packed.new_zeros(v * h * w, channels + 2).index_add(
        0, rays, packed * links.weight[:, None]
    )
    native = torch.cat(
        (raster.features * raster.alpha, raster.depth * raster.alpha, raster.alpha), 1
    )
    expected = native.permute(0, 2, 3, 1).reshape_as(reconstructed)
    torch.testing.assert_close(reconstructed, expected, atol=6e-5, rtol=6e-5)
    if (
        raster.alpha.min() < 0
        or raster.alpha.max() < 0.99
        or links.camera.unique().numel() != v
    ):
        raise AssertionError(
            "Dense renderer scene did not exercise three-camera occlusion"
        )
    return {
        "complete": True,
        "gaussians": n,
        "cameras": v,
        "pair_count": int(links.weight.numel()),
        "max_alpha_feature_weighted_depth_error": float(
            (expected - reconstructed).abs().max()
        ),
    }


def validate(config_path, output, ddp=False):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required")
    c = read_json(config_path)
    base = Path(c["baseline_experiment"])
    config = read_json(base / "config.json")
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    acc = (
        Accelerator(
            mixed_precision="bf16",
            kwargs_handlers=[
                DistributedDataParallelKwargs(find_unused_parameters=True)
            ],
        )
        if ddp
        else None
    )
    rank = acc.process_index if acc else 0
    world_size = acc.num_processes if acc else 1
    if ddp and world_size != 4:
        raise ValueError("DDP acceptance requires four ranks")
    device = acc.device if acc else torch.device("cuda")
    output = Path(output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    if acc:
        acc.wait_for_everyone()
    report = {
        "complete": False,
        "sources": source_identity(),
        "environment": environment_identity(),
        "config_sha256": file_hash(config_path),
        "gpu": torch.cuda.get_device_name(),
        "torch_cuda": torch.version.cuda,
        "training_run_started": False,
        "rank": rank,
        "world_size": world_size,
    }
    if rank == 0:
        write_json(output / "validation.json", report)
    start = time.monotonic()

    def phase(message):
        print(
            f"rank={rank} elapsed={time.monotonic() - start:.1f}s {message}", flush=True
        )

    phase("gsplat CUDA extension preflight")
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("gsplat CUDA extension unavailable")
    phase("Gaussian CPU/CUDA numerical and gradient equivalence")
    report["renderer_oracle"] = validate_renderer(device)
    report["dense_renderer"] = validate_dense_renderer(device)
    phase("loading real train conditions and supervision")
    from flux_mvwd.backend import load_dit, load_text_encoder, checked_text
    from flux_mvwd.lora import inject, load_adapter
    from flux_mvwd.cache import FeatureDataset
    from safetensors.torch import load_file
    from flux3.pipeline import pack

    data = CanonicalDataset(config, "train", max_episodes=1)
    group_index = rank % len(data.groups)
    condition = data.conditions(group_index)
    condition.pop("native_conditions")
    target = data.supervision(group_index)
    root = base / "features/train"
    manifest = read_json(root / "manifest.json")
    cache = FeatureDataset(root, manifest["samples"])
    q = data.groups[group_index]
    indices = []
    for i, row in enumerate(manifest["samples"]):
        query = row["query"]
        if (
            query["episode_id"] == q["episode_id"]
            and query["frame_index"] == q["frame_index"]
        ):
            indices.append(i)
    indices.sort(key=lambda i: manifest["samples"][i]["query"]["robots"][0])
    assert len(indices) == 3
    samples = [cache[i] for i in indices]
    phase("loading frozen DINO teacher")
    teacher, teacher_identity = load_teacher(device)
    with torch.no_grad():
        rgb = target["rgb"].to(device)
        mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        target["teacher"] = teacher.get_intermediate_layers((rgb - mean) / std, n=1)[0][
            :, 1:
        ].cpu()
    del teacher
    torch.cuda.empty_cache()
    target.update(rgb_K=condition["K"], rgb_c2w=condition["c2w"])
    condition, samples, target = (
        move(condition, device),
        move(samples, device),
        move(target, device),
    )
    backbone = load_dit(config, device)
    phase("loaded pretrained FLUX; loading adapters and text encoder")
    inject(backbone, config["training"]["rank"], config["training"]["alpha"])
    load_adapter(
        backbone, load_file(str(Path(c["baseline_checkpoint"]) / "lora.safetensors"))
    )
    model = CanonicalSystem(
        backbone, WorldConfig(**c["world"]), sampler_shift=config["inference"]["shift"]
    ).to(device)
    text = load_text_encoder(config, device)
    model.eval()
    entries = []
    phase("checking zero-adapter pretrained forward equivalence")
    with torch.no_grad():
        for sample in samples:
            ref = []
            ids = []
            for i, (a, b) in enumerate(sample["references"]):
                b = b.clone()
                b[:, 3] = -(i + 1)
                ref.append(a)
                ids.append(b)
            entries.append(
                [
                    checked_text(text, sample["prompt"], cpu=False),
                    (torch.cat(ref), torch.cat(ids)),
                    sample["target"],
                ]
            )
        packed = pack(entries)
        packed.timesteps["image"].fill_(0.5)
        from .native import SceneContext

        initial = model.world(
            condition["bev"],
            condition["world_to_bev"],
            condition["robot_states"],
            generator=torch.Generator(device=device).manual_seed(1),
        )
        context = SceneContext(
            [initial.state],
            condition["K"][None],
            condition["c2w"][None],
            tuple(config["target_hw"]),
            torch.tensor(0.5, device=device),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = backbone(packed)
            actual, states, _ = model.dit(packed, context)
        error = (reference.float() - actual.float()).abs().max().item()
        if error != 0:
            raise AssertionError(
                f"Zero adapter differs from pretrained baseline: {error}"
            )
    del reference, actual, packed, entries, states, initial, context
    torch.cuda.empty_cache()
    model.train()
    phase("full two-step method forward/backward")
    torch.cuda.reset_peak_memory_stats()
    generator = torch.Generator(device=device).manual_seed(9 + rank)
    train_model = acc.prepare(model) if acc else model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, parts = train_model(condition, samples, target, text, generator, "joint")
    if acc:
        acc.backward(loss)
    else:
        loss.backward()
    torch.cuda.synchronize()
    phase("checking finite gradients and distributed synchronization")
    bad = [
        n
        for n, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    if bad:
        raise FloatingPointError("Nonfinite parameter gradients: " + str(bad))
    norms = {
        n: float(p.grad.norm())
        for n, p in model.named_parameters()
        if p.grad is not None
        and ("feedback" in n and n.endswith("out.weight") or n == "world.field.weight")
    }
    if not norms or not all(x > 0 for x in norms.values()):
        raise AssertionError("Missing active world/adapter gradient")
    for label, parameter_prefix in (
        ("memory_candidate", "dit.updater.candidate."),
        ("geometry_gate", "dit.updater.geometry_gate."),
        ("mvs_calibration", "dit.updater.mvs.calibrate."),
    ):
        gradients = [
            p.grad.detach().square().sum()
            for n, p in model.named_parameters()
            if n.startswith(parameter_prefix) and p.grad is not None
        ]
        report.setdefault("updater_gradient_norms", {})[label] = (
            float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
        )
    if acc:
        vector = torch.tensor([norms[n] for n in sorted(norms)], device=device)
        all_norms = acc.gather(vector).reshape(world_size, -1)
        difference = (all_norms - all_norms[0]).abs().max().item()
        if difference > 1e-6:
            raise AssertionError("DDP gradients are not synchronized")
        report["ddp_max_gradient_norm_difference"] = difference
    report.update(
        complete=True,
        zero_adapter_max_velocity_error=error,
        full_method_loss=float(loss),
        losses={k: float(v.detach()) for k, v in parts.items()},
        gradient_norms=norms,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        seconds=time.monotonic() - start,
        teacher=teacher_identity,
    )
    write_json(output / f"rank_{rank:04d}.json", report)
    if acc:
        acc.wait_for_everyone()
    if rank == 0:
        reports = [read_json(output / f"rank_{i:04d}.json") for i in range(world_size)]
        write_json(
            output / "validation.json",
            {
                **report,
                "ranks": reports,
                "complete": all(r["complete"] for r in reports),
            },
        )
        print(json.dumps(read_json(output / "validation.json"), indent=2))
    if acc:
        acc.end_training()
