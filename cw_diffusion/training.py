"""Four-GPU coupled training with exact frame sampling, accumulation and full-state recovery."""

import json, time, signal
from pathlib import Path
import torch
from flux_mvwd.common import read_json, write_json, digest
from flux_mvwd.training_state import epoch_indices
from .config import WorldConfig
from .system import CanonicalSystem
from .workflow import config_at, open_group_cache, move
from .checkpoint import (
    save_checkpoint,
    load_checkpoint,
    load_model,
    training_contract,
)


def build_system(p, c, device):
    from flux_mvwd.backend import load_dit
    from flux_mvwd.lora import inject, load_adapter
    from safetensors.torch import load_file

    base = read_json(p / "baseline_config.json")
    backbone = load_dit(base, device)
    inject(backbone, base["training"]["rank"], base["training"]["alpha"])
    load_adapter(
        backbone, load_file(str(Path(c["baseline_checkpoint"]) / "lora.safetensors"))
    )
    if c["training"]["stage"] != "joint":
        backbone.requires_grad_(False)
    model = CanonicalSystem(
        backbone, WorldConfig(**c["world"]), sampler_shift=base["inference"]["shift"]
    ).to(device)
    if c["training"]["stage"] == "fusion":
        model.world.requires_grad_(False)
    return model


def optimizer_groups(model, settings):
    groups = {"new": [], "backbone": []}
    for name, param in model.named_parameters():
        if param.requires_grad:
            groups["backbone" if name.startswith("dit.backbone.") else "new"].append(
                param
            )
    result = []
    for kind, params in groups.items():
        if params:
            result.append(
                {
                    "params": params,
                    "lr": settings["backbone_learning_rate"]
                    if kind == "backbone"
                    else settings["learning_rate"],
                    "group_kind": kind,
                }
            )
    if not result:
        raise ValueError("No trainable method parameters")
    return result


def distributed_stop_requested(accelerator, interrupted, stop_file):
    local = interrupted or (stop_file is not None and stop_file.exists())
    flag = torch.tensor(int(local), device=accelerator.device)
    return bool(accelerator.reduce(flag, reduction="sum").item())


def train(
    experiment,
    name,
    resume=None,
    initialize_from=None,
    max_updates=None,
    stop_at=None,
    stop_file=None,
):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, set_seed
    from flux_mvwd.backend import load_text_encoder

    p, c = config_at(experiment)
    if c["world"]["render_backend"] != "gsplat":
        raise ValueError(
            "Research training requires production gsplat; reference renderer is unit-test only"
        )
    settings = c["training"]
    accum = settings["accumulation"]
    acc = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=accum,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if acc.device.type != "cuda":
        raise ValueError(
            "Real pretrained training requires an explicitly authorized GPU allocation"
        )
    if acc.num_processes != settings.get("world_size", 4):
        raise ValueError(
            "Training rank count differs from declared plan; use the existing-allocation launcher"
        )
    set_seed(settings["seed"])
    device = acc.device
    dataset = open_group_cache(p, c, "train")
    val = open_group_cache(p, c, "val")
    if not dataset.meta.get("full_split") or not val.meta.get("full_split"):
        raise ValueError(
            "Formal method training requires complete train and val caches"
        )
    contract = training_contract(p, settings, dataset, val, max_updates)
    budget = contract["target_updates"]
    if stop_at is not None and not 0 < stop_at < budget:
        raise ValueError(
            "Bounded pilot stop must be inside the declared full trajectory"
        )
    output = p / "training" / name
    if acc.is_main_process:
        output.mkdir(exist_ok=False)
    acc.wait_for_everyone()
    model = build_system(p, c, device)
    text = (
        None
        if settings["stage"] == "world"
        else load_text_encoder(read_json(p / "baseline_config.json"), device)
    )
    if initialize_from:
        load_model(initialize_from, model)
    params = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, settings), weight_decay=0.01, fused=True
    )
    generator = torch.Generator(device=device).manual_seed(
        settings["seed"] + acc.process_index
    )
    progress = {"step": 0, "epoch": 0, "cursor": 0, "global_groups_seen": 0}
    if resume and initialize_from:
        raise ValueError("Choose exact resume or weight initialization")
    if resume:
        progress = load_checkpoint(
            resume, model, optimizer, contract, acc.process_index, device, generator
        )
    model, optimizer = acc.prepare(model, optimizer)
    write_json(output / f"contract_rank_{acc.process_index:04d}.json", contract)
    stop = [False]
    stop_file = Path(stop_file) if stop_file is not None else None

    def stop_requested():
        stop[0] = distributed_stop_requested(acc, stop[0], stop_file)
        return stop[0]

    def interrupt(*_):
        stop[0] = True

    old = {s: signal.signal(s, interrupt) for s in [signal.SIGINT, signal.SIGTERM]}
    started = time.monotonic()

    def save(label):
        save_checkpoint(
            output / label, model, optimizer, progress, contract, acc, generator
        )

    def validate():
        raw = acc.unwrap_model(model)
        raw.eval()
        result = torch.zeros(2, dtype=torch.float64, device=device)
        # All ranks poll on the same boundaries, including a padded final round.
        with torch.no_grad():
            for offset in range(0, len(val), acc.num_processes):
                if offset % (8 * acc.num_processes) == 0 and stop_requested():
                    raw.train()
                    return
                i = offset + acc.process_index
                if i >= len(val):
                    continue
                sample = move(val[i], device)
                g = torch.Generator(device=device).manual_seed(
                    int(digest([137, i])[:15], 16)
                )
                with acc.autocast():
                    loss, _ = raw(
                        sample["condition"],
                        sample["samples"],
                        sample["supervision"],
                        text,
                        g,
                        settings["stage"],
                    )
                result[0] += loss.detach()
                result[1] += 1
        result = acc.reduce(result, reduction="sum")
        if not torch.isfinite(result).all():
            raise FloatingPointError(
                f"Nonfinite full validation at saved step {progress['step']}"
            )
        if acc.is_main_process:
            with (output / "validation.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "step": progress["step"],
                            "loss": (result[0] / result[1]).item(),
                            "groups": int(result[1]),
                            "fixed_seed": 137,
                        }
                    )
                    + "\n"
                )
        raw.train()

    stop_requested()
    while progress["step"] < budget and not stop[0]:
        order = epoch_indices(
            len(dataset), settings["seed"], progress["epoch"], acc.num_processes, accum
        )
        local = order[acc.process_index :: acc.num_processes]
        cursor = progress["cursor"]

        class Ordered(torch.utils.data.Dataset):
            def __len__(self):
                return len(local) - cursor

            def __getitem__(self, i):
                return dataset[local[cursor + i]]

        loader = torch.utils.data.DataLoader(
            Ordered(),
            batch_size=1,
            shuffle=False,
            num_workers=settings["workers"],
            pin_memory=True,
            collate_fn=lambda x: x,
            **({"prefetch_factor": 2} if settings["workers"] else {}),
        )
        group_losses = []
        for batch in loader:
            sample = move(batch[0], device)
            for param_group in optimizer.param_groups:
                if param_group["group_kind"] == "backbone":
                    warmup = max(1, settings.get("backbone_warmup_updates", 1))
                    param_group["lr"] = settings["backbone_learning_rate"] * min(
                        1.0, progress["step"] / warmup
                    )
            with acc.accumulate(model):
                with acc.autocast():
                    loss, parts = model(
                        sample["condition"],
                        sample["samples"],
                        sample["supervision"],
                        text,
                        generator,
                        settings["stage"],
                    )
                group_losses.append(loss.detach())
                acc.backward(loss)
                if acc.sync_gradients:
                    reduced = acc.reduce(
                        torch.stack(group_losses).mean(), reduction="mean"
                    )
                    gradient_norm = acc.clip_grad_norm_(params, 1.0)
                    if not bool(
                        torch.isfinite(reduced) & torch.isfinite(gradient_norm)
                    ):
                        raise FloatingPointError(
                            f"Nonfinite method loss or gradient before optimizer update {progress['step'] + 1}"
                        )
                optimizer.step()
                optimizer.zero_grad()
            progress["cursor"] += 1
            if acc.sync_gradients:
                progress["step"] += 1
                progress["global_groups_seen"] += acc.num_processes * accum
                if progress["cursor"] == len(local):
                    progress["epoch"] += 1
                    progress["cursor"] = 0
                group_losses.clear()
                if acc.is_main_process:
                    row = {
                        **progress,
                        "loss": float(reduced),
                        "gradient_norm": float(gradient_norm),
                        "elapsed_seconds": time.monotonic() - started,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated(device)
                        / 2**30,
                        "rank0_last_microbatch_losses": {
                            k: float(v.detach()) for k, v in parts.items()
                        },
                    }
                    with (output / "loss.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(row, flush=True)
                if stop_at is not None and progress["step"] >= stop_at:
                    stop[0] = True
                if stop_requested():
                    break
                validate_epoch = progress["cursor"] == 0 and settings.get(
                    "validate_each_epoch", True
                )
                if (
                    validate_epoch
                    or progress["step"] % settings["checkpoint_every"] == 0
                ):
                    save(f"step_{progress['step']:08d}")
                if validate_epoch:
                    validate()
                if stop[0] or progress["step"] >= budget:
                    break
        del loader
    save("final" if progress["step"] >= budget else "interrupted")
    for sig, handler in old.items():
        signal.signal(sig, handler)
    acc.end_training()
