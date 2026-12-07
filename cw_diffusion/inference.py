"""GT-free synchronous generation with persistent per-CFG-branch canonical memory."""

from pathlib import Path
import json
import torch
from flux_mvwd.common import read_json, write_json, sample_seed, digest, file_hash
from flux_mvwd.backend import load_encoders, checked_text, encode_image
from .workflow import config_at, move
from .data import CanonicalDataset
from .native import SceneContext
from .training import build_system
from .checkpoint import load_model, source_identity, environment_identity


@torch.inference_mode()
def infer(
    experiment,
    name,
    checkpoint,
    split="test",
    seed=42,
    max_episodes=None,
    resume_predictions=None,
    selection=None,
    world_mode="full",
    held_out_robot=None,
):
    from accelerate import Accelerator
    from flux3.pipeline import pack, scaled_ids, to_pil
    from flux3.autoencoder import latent_shape, latent_ids
    from flux3.sampling import timesteps

    p, c = config_at(experiment)
    if world_mode not in (
        "full",
        "no-feedback",
        "read-only",
        "freeze-appearance",
        "no-geometry",
    ):
        raise ValueError("Unknown world diagnostic mode")
    if held_out_robot is not None and held_out_robot not in (0, 1, 2):
        raise ValueError("Held-out robot must be a benchmark camera index")
    writers = tuple(i for i in range(3) if i != held_out_robot)
    if world_mode == "read-only":
        writers = ()
    acc = Accelerator()
    device = acc.device
    if device.type != "cuda":
        raise ValueError("Real generation requires an authorized GPU allocation")
    config = read_json(p / "baseline_config.json")
    data = CanonicalDataset(config, split, max_episodes=max_episodes)
    if selection is not None:
        if max_episodes is not None:
            raise ValueError("Selection and max_episodes are mutually exclusive")
        from flux_mvwd.selection import selected_records

        manifest = read_json(selection)
        data.data.records = selected_records(
            manifest,
            data.data.records,
            config=config,
            split=split,
            split_hash=data.data.split_hash,
            release=data.data.meta["release_id"],
        )
        data.data.by_id = {r["id"]: r for r in data.data.records}
        data.data.selection_hash = manifest["selection_sha256"]
        groups_by_episode = {}
        for group in data.groups:
            groups_by_episode.setdefault(group["episode_id"], []).append(group)
        data.groups = [
            group
            for record in data.data.records
            for group in groups_by_episode[record["id"]]
        ]
    output = (
        Path(resume_predictions).resolve()
        if resume_predictions
        else p / "predictions" / name
    )
    if not output.resolve().is_relative_to((p / "predictions").resolve()):
        raise ValueError(
            "Resume directory must belong to the same independent method experiment"
        )
    meta = {
        "schema": "flux3-mvwd-predictions-v1",
        "complete": False,
        "method": "BEV-Grounded-Canonical-World-Diffusion-v2",
        "config": config,
        "dataset": data.data.provenance(),
        "base_seed": seed,
        "ground_truth_loaded": False,
        "lora_sha256": digest(read_json(Path(checkpoint) / "metadata.json")["files"]),
        "seed_policy": "independent-query-sha256",
        "versions": environment_identity(),
        "view_count": len(data.groups) * 3,
        "method_sources": source_identity(),
        "method_checkpoint": str(Path(checkpoint).resolve()),
        "method_checkpoint_sha256": file_hash(Path(checkpoint) / "metadata.json"),
        "cross_view_exchange": world_mode not in ("no-feedback", "read-only"),
        "world_mode": world_mode,
        "held_out_robot": held_out_robot,
        "world_write_views": list(writers),
        "generation_mode": "coupled-three-view-separate-native-streams",
        "memory_scope": "one shared appearance state per synchronous frame and CFG branch",
    }
    from .prediction_store import PredictionStore

    lock = None
    if acc.is_main_process:
        store = PredictionStore(output, meta, create=not bool(resume_predictions))
        import fcntl

        lock = (output / ".writer.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acc.wait_for_everyone()
    store = PredictionStore(output, meta)
    owned = range(acc.process_index, len(data.groups), acc.num_processes)
    pending = [i for i in owned if store.read_group(i, data.groups[i]) is None]
    if not pending:
        print(
            f"rank={acc.process_index} all assigned synchronous frames already complete",
            flush=True,
        )
    else:
        model = build_system(p, c, device).eval()
        load_model(
            checkpoint,
            model,
            {
                "experiment_manifest_sha256": file_hash(p / "manifest.json"),
                "config_sha256": file_hash(p / "config.json"),
                "sources": source_identity(),
                "environment": environment_identity(),
            },
        )
        vae, text = load_encoders(config, device)
    h, w = config["target_hw"]
    fh, fw = latent_shape(h, w)
    captions = Path(c["baseline_experiment"]) / "captions" / split
    cm = read_json(captions / "manifest.json")
    if not cm.get("complete") or cm["ground_truth_loaded"]:
        raise ValueError("Complete GT-free captions required")
    lookup = {
        (
            r["query"]["episode_id"],
            r["query"]["frame_index"],
            r["query"]["robots"][0],
        ): r
        for r in cm["samples"]
    }
    schedule = timesteps(config["inference"]["steps"], config["inference"]["shift"])
    with (output / f"{name}_rank_{acc.process_index:04d}.jsonl").open("x") as stream:
        for index in pending:
            raw = data.conditions(index)
            native = raw.pop("native_conditions")
            condition = move(raw, device)
            group = raw["group"]
            generator = torch.Generator(device=device).manual_seed(
                int(digest([seed, group, "world-appearance"])[:15], 16)
            )
            with torch.autocast(device_type="cuda", enabled=False):
                initial = model.world(
                    condition["bev"],
                    condition["world_to_bev"],
                    condition["robot_states"],
                    generator=generator,
                )
            states = [initial.state, initial.state]
            samples = []
            prompts = []
            seeds = []
            idlist = []
            images = []
            for robot, cond in enumerate(native):
                cap = read_json(
                    captions
                    / lookup[(group["episode_id"], group["frame_index"], robot)]["path"]
                )
                from flux_mvwd.preparation import input_key

                caption_row = lookup[(group["episode_id"], group["frame_index"], robot)]
                if cap["ground_truth_loaded"] is not False or any(
                    file_hash(captions / f) != sha
                    for f, sha in caption_row["files"].items()
                ):
                    raise ValueError("Caption file/provenance differs")
                if cap["input_sha256"] != input_key(cond):
                    raise ValueError("Caption belongs to different BEV/camera input")
                s = sample_seed(
                    seed,
                    data.data.meta["release_id"],
                    group["episode_id"],
                    group["frame_index"],
                    [robot],
                    "independent",
                )
                seeds.append(s)
                noise = (
                    torch.randn(
                        (fh * fw, 128), generator=torch.Generator().manual_seed(s)
                    )
                    .to(torch.bfloat16)
                    .float()
                    .to(device)
                )
                ids = latent_ids(fh, fw, device)
                idlist.append(ids)
                images.append(noise)
                refs = []
                refids = []
                for j, im in enumerate(cond["images"]):
                    a, b = encode_image(vae, im, device)
                    a, b = a.to(device), b.to(device)
                    b = b.clone()
                    b[:, 3] = -(j + 1)
                    refs.append(a)
                    refids.append(b)
                samples.append((torch.cat(refs), torch.cat(refids)))
                prompts.append(cap["prompt"])
            texts = [checked_text(text, "", cpu=False)] + [
                checked_text(text, s, cpu=False) for s in prompts
            ]
            current = torch.cat(images)
            trace = []
            for ti in range(len(schedule) - 1):
                t = schedule[ti].to(device)
                delta = float(schedule[ti + 1] - schedule[ti])
                entries = []
                for branch in [0, 1]:
                    for robot in range(3):
                        entries.append(
                            [
                                texts[0] if branch == 0 else texts[robot + 1],
                                samples[robot],
                                (
                                    current[robot * fh * fw : (robot + 1) * fh * fw],
                                    scaled_ids(idlist[robot]),
                                ),
                            ]
                        )
                packed = pack(entries)
                packed.timesteps["image"].fill_(float(t))
                context = SceneContext(
                    states,
                    condition["K"][None].expand(2, -1, -1, -1),
                    condition["c2w"][None].expand(2, -1, -1, -1),
                    (h, w),
                    t,
                    write_views=writers,
                    enable_read=world_mode != "no-feedback",
                    enable_appearance=world_mode
                    not in ("read-only", "freeze-appearance"),
                    enable_geometry=world_mode not in ("read-only", "no-geometry"),
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    velocity, states, aux = model.dit(packed, context)
                if ti % 5 == 0 or ti == len(schedule) - 2:
                    for branch, state in enumerate(states):
                        mem = state.geometry.features
                        base = state.base_features
                        ratio = (mem - base).float().square().mean(-1).sqrt() / (
                            base.float().square().mean(-1).sqrt().clamp_min(0.1)
                        )
                        read_ratio = torch.stack(
                            [x[branch]["max_read_ratio"] for x in aux]
                        ).max()
                        trace.append(
                            dict(
                                step=ti + 1,
                                cfg_branch=branch,
                                max_memory_residual_ratio=float(ratio.max()),
                                max_read_residual_ratio=float(read_ratio),
                                max_effective_read_ratio=float(
                                    torch.stack(
                                        [
                                            x[branch]["max_effective_read_ratio"]
                                            for x in aux
                                        ]
                                    ).max()
                                ),
                                max_geometry_displacement_m=float(
                                    (state.geometry.means - state.prior_means)
                                    .norm(dim=-1)
                                    .max()
                                ),
                                max_mvs_confidence=float(
                                    torch.stack(
                                        [
                                            x[branch]["mvs_confidence"].amax()
                                            for x in aux
                                        ]
                                    ).max()
                                ),
                                mean_appearance_confidence=float(
                                    state.appearance_confidence.mean()
                                )
                                if state.appearance_confidence is not None
                                else 0.0,
                                velocity_rms=float(
                                    velocity.chunk(2)[branch]
                                    .float()
                                    .square()
                                    .mean()
                                    .sqrt()
                                ),
                            )
                        )
                        if (
                            not torch.isfinite(ratio).all()
                            or not torch.isfinite(read_ratio)
                            or float(ratio.max())
                            > c["world"]["memory_residual_rms"] + 1e-4
                            or float(read_ratio)
                            > c["world"]["read_residual_fraction"] + 1e-4
                        ):
                            raise FloatingPointError(
                                "World feedback exceeded its declared amplitude bounds"
                            )
                unconditional, conditional = velocity.chunk(2)
                current = current + delta * (
                    unconditional.float()
                    + config["inference"]["guidance"]
                    * (conditional.float() - unconditional.float())
                )
            stage = store.staging(index, name)
            write_json(stage / "world_rollout.json", {"group": group, "trace": trace})
            frame_rows = []
            for robot, tokens in enumerate(current.chunk(3)):
                image = to_pil(vae.decode(tokens, idlist[robot]))
                relative = store.frame_path(group) / f"robot_{robot:02d}.png"
                dest = stage / f"robot_{robot:02d}.png"
                image.save(dest)
                row = {
                    **group,
                    "robot_id": robot,
                    "seed": seeds[robot],
                    "group_robots": [robot],
                    "path": str(relative),
                    "sha256": file_hash(dest),
                    "world_rollout_path": str(relative.parent / "world_rollout.json"),
                    "world_rollout_sha256": file_hash(stage / "world_rollout.json"),
                }
                write_json(
                    dest.with_suffix(".generation.json"),
                    {
                        **row,
                        "prompt": prompts[robot],
                        "ground_truth_loaded": False,
                        "world_seed": int(
                            digest([seed, group, "world-appearance"])[:15], 16
                        ),
                    },
                )
                # Export diagnostic predicted geometry, never a GT map.
                import numpy as np
                from .rendering import render
                from .geometry import resize_intrinsics

                sh, sw = h // 4, w // 4
                world = states[1].geometry
                geometry = render(
                    world,
                    resize_intrinsics(
                        condition["K"][robot : robot + 1], (h, w), (sh, sw)
                    ),
                    condition["c2w"][robot : robot + 1],
                    sh,
                    sw,
                    c["world"]["render_backend"],
                    c["world"]["near"],
                    c["world"]["far"],
                )
                labels = model.criterion.semantic(
                    geometry.features.permute(0, 2, 3, 1)
                ).argmax(-1)[0]
                geometry_file = dest.with_suffix(".world_geometry.npz")
                np.savez_compressed(
                    geometry_file,
                    depth=geometry.depth[0, 0].cpu().numpy(),
                    alpha=geometry.alpha[0, 0].cpu().numpy(),
                    semantic=labels.cpu().numpy().astype(np.uint8),
                    K=resize_intrinsics(condition["K"][robot], (h, w), (sh, sw))
                    .cpu()
                    .numpy(),
                    camera_to_local_world=condition["c2w"][robot].cpu().numpy(),
                )
                row["world_geometry_path"] = str(
                    relative.with_suffix(".world_geometry.npz")
                )
                row["world_geometry_sha256"] = file_hash(geometry_file)
                frame_rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            store.commit(index, group, stage, frame_rows)
            print(
                f"rank={acc.process_index} generated synchronous frame={index + 1}/{len(data.groups)}",
                flush=True,
            )
    acc.wait_for_everyone()
    if acc.is_main_process:
        store.finish(data.groups, name)
    acc.wait_for_everyone()
    if lock is not None:
        lock.close()
