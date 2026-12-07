"""Full coupled method, with native independent streams and shared synchronous-world feedback."""

from contextlib import nullcontext
from dataclasses import replace

import torch
from torch import nn
from .world import WorldEncoder
from .native import CanonicalDiT, SceneContext
from .losses import CanonicalLoss, masked_mean


def sample_rollout(cfg, generator, device):
    mix = cfg.rollout_mix or ((0, cfg.burn_in_steps, 1),)
    draw, duration, offset, from_noise = torch.rand(
        4, device=device, generator=generator
    ).tolist()
    draw *= sum(weight for _, _, weight in mix)
    for low, high, weight in mix:
        if draw < weight:
            break
        draw -= weight
    prefix = low + int(duration * (high - low + 1))
    # Long prefixes begin at pure noise. Short and medium windows still supervise
    # every schedule step, including the low-noise end of the actual sampler.
    start = (
        0
        if low > cfg.burn_in_steps and from_noise < 0.5
        else int(offset * (cfg.sampler_steps - cfg.unroll_steps - prefix + 1))
    )
    return start, prefix


class CanonicalSystem(nn.Module):
    def __init__(self, backbone, cfg, *, sampler_shift=16.0):
        super().__init__()
        self.cfg = cfg
        self.sampler_shift = sampler_shift
        self.world = WorldEncoder(cfg)
        self.dit = CanonicalDiT(backbone, cfg)
        self.criterion = CanonicalLoss(cfg)

    def training_loss(
        self, condition, samples, supervision, text_encoder, generator, stage="joint"
    ):
        """Supervision is separate and never forwarded to world/feedback inference modules."""
        with torch.autocast(device_type=condition["bev"].device.type, enabled=False):
            pred = self.world(
                condition["bev"],
                condition["world_to_bev"],
                condition["robot_states"],
                generator=generator,
            )
            losses, mapping = self.criterion.layout(pred, supervision)
            losses.update(self.criterion.geometry(pred, supervision))
            if stage == "world":
                from .geometry import resize_intrinsics
                from .rendering import render

                image_hw = tuple(supervision["rgb"].shape[-2:])
                token_hw = tuple(size // 16 for size in image_hw)
                initial = render(
                    pred.state.geometry,
                    resize_intrinsics(condition["K"], image_hw, token_hw),
                    condition["c2w"],
                    *token_hw,
                    self.cfg.render_backend,
                    self.cfg.near,
                    self.cfg.far,
                )
                losses.update(
                    self.criterion.distill(initial.features, initial.alpha, supervision)
                )
        if stage == "world":
            return self.criterion.total(losses), losses
        from flux3.pipeline import pack
        from flux_mvwd.backend import checked_text

        device = condition["bev"].device
        from flux3.sampling import timesteps

        schedule = timesteps(self.cfg.sampler_steps, self.sampler_shift).to(device)
        start, prefix = sample_rollout(self.cfg, generator, device)
        t = schedule[start]
        holdout = (
            torch.rand((), device=device, generator=generator)
            < self.cfg.held_out_probability
        ).item()
        held_out = (
            int(
                torch.randint(
                    0, len(samples), (), device=device, generator=generator
                ).item()
            )
            if holdout
            else None
        )
        writers = tuple(i for i in range(len(samples)) if i != held_out)
        noise = [
            torch.randn(s["target"][0].shape, device=device, generator=generator)
            for s in samples
        ]
        x = [((1 - t) * s["target"][0].float() + t * n) for s, n in zip(samples, noise)]
        text_drop = torch.rand((), device=device, generator=generator) < 0.1
        data = []
        for s, current in zip(samples, x):
            text = (
                checked_text(text_encoder, "" if text_drop else s["prompt"], cpu=False)
                if s.get("text") is None
                else (s["unconditional"] if text_drop else s["text"])
            )
            refs = []
            ids = []
            for i, (tokens, pos) in enumerate(s["references"]):
                pos = pos.clone()
                pos[:, 3] = -(i + 1)
                refs.append(tokens)
                ids.append(pos)
            data.append(
                [text, (torch.cat(refs), torch.cat(ids)), (current, s["target"][1])]
            )
        state = pred.state
        flow = []
        diagnostic = None
        for step in range(prefix + self.cfg.unroll_steps):
            for entry, current in zip(data, x):
                entry[2] = (current.to(torch.bfloat16), entry[2][1])
            packed = pack(data)
            packed.timesteps["image"].fill_(t.detach().item())
            context = SceneContext(
                [state],
                condition["K"][None],
                condition["c2w"][None],
                tuple(supervision["rgb"].shape[-2:]),
                t,
                write_views=writers,
            )
            # Avoid storing no-grad casts of trainable weights in the suffix's autocast cache.
            prefix_autocast = (
                torch.autocast(
                    device.type,
                    enabled=torch.is_autocast_enabled(device.type),
                    cache_enabled=False,
                )
                if step < prefix
                else nullcontext()
            )
            with (
                torch.set_grad_enabled(torch.is_grad_enabled() and step >= prefix),
                prefix_autocast,
            ):
                velocity, states, aux = self.dit(packed, context)
                state = states[0]
                diagnostic = aux[-1][0]
                mvs_diagnostic = aux[max(0, len(aux) - 2)][0]
                pieces = velocity.split([len(a) for a in x])
                if step >= prefix:
                    per_view = torch.stack(
                        [
                            (v.float() - (n - s["target"][0].float())).square().mean()
                            for v, n, s in zip(pieces, noise, samples)
                        ]
                    )
                    flow.append(
                        per_view.mean()
                        if held_out is None
                        else (per_view.sum() + per_view[held_out]) / (len(samples) + 1)
                    )
                next_t = schedule[start + step + 1]
                x = [
                    current + (next_t - t) * v.float() for current, v in zip(x, pieces)
                ]
                t = next_t
            if prefix and step == prefix - 1:
                # Preserve the trainable anchor connection while truncating history.
                detached = state.detached()
                g = pred.state.geometry
                state = replace(
                    detached,
                    base_features=g.features,
                    prior_means=g.means,
                    geometry=replace(
                        g,
                        features=g.features
                        + (detached.geometry.features - g.features.detach()),
                        means=g.means + (detached.geometry.means - g.means.detach()),
                    ),
                )
        losses["flow"] = torch.stack(flow).mean()
        with torch.autocast(device_type=device.type, enabled=False):
            from .rendering import render
            from .geometry import resize_intrinsics

            token_hw = diagnostic["features"].shape[-2:]
            rendered = render(
                state.geometry,
                resize_intrinsics(
                    condition["K"], tuple(supervision["rgb"].shape[-2:]), token_hw
                ),
                condition["c2w"],
                *token_hw,
                self.cfg.render_backend,
                self.cfg.near,
                self.cfg.far,
            )
            diagnostic = {
                **diagnostic,
                "shared_features": rendered.features,
                "alpha": rendered.alpha,
            }
            losses.update(
                self.criterion.appearance(
                    diagnostic,
                    supervision,
                    pred,
                    mapping,
                    held_out=held_out,
                    observations=tuple(block[0]["features"] for block in aux),
                )
            )
            gt = supervision["depth_linear"]
            valid = torch.isfinite(gt) & (gt > self.cfg.near) & (gt < self.cfg.far)
            # Depth head is in RGB cameras; register GT geometry instead of reusing an unregistered map.
            from .geometry import unproject, project, resize_intrinsics, sample_map

            h, w = mvs_diagnostic["depth"].shape[-2:]
            terms = []
            for i in writers:
                xyz = unproject(
                    torch.where(valid[i], gt[i], torch.ones_like(gt[i])),
                    supervision["geometry_K"][i],
                    supervision["modality_c2w"]["depth_linear"][i],
                ).reshape(-1, 3)
                grid, z, inside = project(
                    xyz,
                    resize_intrinsics(
                        condition["K"][i], tuple(supervision["rgb"].shape[-2:]), (h, w)
                    ),
                    condition["c2w"][i],
                    h,
                    w,
                    self.cfg.near,
                    self.cfg.far,
                )
                estimate = sample_map(mvs_diagnostic["depth"][i : i + 1], grid[None])[
                    0, :, 0
                ]
                conf = sample_map(
                    mvs_diagnostic["mvs_confidence"][i : i + 1], grid[None]
                )[0, :, 0]
                good = valid[i].flatten() & inside
                terms.append(masked_mean((estimate - z).abs() * conf.detach(), good))
            losses["mvs_depth"] = torch.stack(terms).mean()
        # Supervise the refined world itself, so the geometry update cannot be an unused side head.
        from .rendering import render

        gt_depth = supervision["depth_linear"]
        shape = (gt_depth.shape[-2] // 4, gt_depth.shape[-1] // 4)
        clean = torch.nan_to_num(gt_depth, nan=0, posinf=0)
        valid = (
            torch.isfinite(gt_depth)
            & (gt_depth > self.cfg.near)
            & (gt_depth < self.cfg.far)
        )
        reference = torch.nn.functional.interpolate(
            clean[:, None], shape, mode="nearest-exact"
        )
        valid = (
            torch.nn.functional.interpolate(
                valid[:, None].float(), shape, mode="nearest-exact"
            )
            > 0.5
        )
        refined = render(
            state.geometry,
            resize_intrinsics(supervision["geometry_K"], gt_depth.shape[-2:], shape),
            supervision["modality_c2w"]["depth_linear"],
            *shape,
            self.cfg.render_backend,
            self.cfg.near,
            self.cfg.far,
        )
        losses["refined_depth"] = masked_mean(
            (
                refined.depth.clamp_min(0.01).log() - reference.clamp_min(0.01).log()
            ).abs(),
            valid,
        )
        losses["geometry_step"] = (
            (
                (state.geometry.means - state.prior_means)
                / state.geometry.scales.detach().clamp_min(0.01)
            )
            .square()
            .mean()
        )
        return self.criterion.total(losses), losses

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
