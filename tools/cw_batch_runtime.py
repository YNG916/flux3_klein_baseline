"""Plan and verify restartable full CW training on an explicitly supplied Slurm job."""

import argparse
from pathlib import Path
import os
import sys

from flux_mvwd.common import file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def verify_checkpoint(path, contract):
    path = Path(path)
    m = read_json(path / "metadata.json")
    if not m.get("complete") or m.get("contract") != contract:
        raise ValueError("Incomplete checkpoint or different frozen training contract")
    expected = {
        "model.pt",
        "optimizer.pt",
        *[f"rank_{i:04d}.pt" for i in range(contract["world_size"])],
    }
    if set(m["files"]) != expected:
        raise ValueError("Missing model, optimizer or rank RNG state")
    for name, sha in m["files"].items():
        if file_hash(path / name) != sha:
            raise ValueError("Checkpoint checksum differs: " + name)
    progress = m["progress"]
    local = contract["padded_groups"] // contract["world_size"]
    accum = contract["accumulation"]
    if not (0 <= progress["cursor"] < local) or progress["cursor"] % accum:
        raise ValueError("Invalid checkpoint sampler cursor")
    if (
        progress["step"]
        != progress["epoch"] * (local // accum) + progress["cursor"] // accum
    ):
        raise ValueError("Checkpoint is not an optimizer boundary")
    if (
        progress["global_groups_seen"]
        != progress["step"] * accum * contract["world_size"]
    ):
        raise ValueError("Checkpoint sample count differs")
    return m


def acceptance_matches(report, manifest, config):
    return (
        report.get("complete") is True
        and report.get("world_size") == config["training"]["world_size"]
        and report.get("sources") == manifest["sources"]
        and report.get("environment") == manifest["environment"]
        and report.get("config_sha256") == manifest.get("recipe_sha256")
        and report.get("renderer_oracle", {}).get(
            "sparse_render_alpha_and_feature_parity"
        )
        and report.get("dense_renderer", {}).get("complete")
        and report.get("zero_adapter_max_velocity_error") == 0
        and report.get("ddp_max_gradient_norm_difference", float("inf")) <= 1e-6
    )


def create_plan(
    experiment,
    attempt,
    output,
    allow_fresh=False,
    allocation=None,
    acceptance=None,
    stop_at=None,
):
    from cw_diffusion.workflow import config_at, open_group_cache
    from cw_diffusion.checkpoint import training_contract

    if Path(attempt).name != attempt or attempt in (".", ".."):
        raise ValueError("Simple unique attempt name required")
    p, c = config_at(experiment)
    if acceptance is not None:
        acceptance = Path(acceptance).resolve()
        if not acceptance_matches(
            read_json(acceptance), read_json(p / "manifest.json"), c
        ):
            raise ValueError("Four-GPU acceptance differs from the frozen recipe")
    caches = {s: open_group_cache(p, c, s) for s in ("train", "val")}
    if any(
        not x.meta.get("complete") or not x.meta.get("full_split")
        for x in caches.values()
    ):
        raise ValueError("Full verified train/val caches required")
    settings = c["training"]
    contract = training_contract(p, settings, caches["train"], caches["val"])
    budget = contract["target_updates"]
    candidates = []
    for f in (p / "training").glob("*/*/metadata.json"):
        m = read_json(f)
        if m.get("complete"):
            if m.get("contract") != contract:
                raise ValueError(
                    "Foreign complete checkpoint within experiment: " + str(f)
                )
            candidates.append((m["progress"]["step"], f.stat().st_mtime_ns, f.parent))
    if candidates:
        step, _, checkpoint = max(candidates)
        verify_checkpoint(checkpoint, contract)
        resume = str(checkpoint.resolve())
    elif allow_fresh and not any((p / "training").iterdir()):
        step, resume = 0, None
    else:
        raise ValueError(
            "No complete checkpoint. Starting at step zero requires explicit authorization "
            "and an unused experiment training directory."
        )
    if (p / "steps" / f"{attempt}.json").exists() or (
        p / "training" / attempt
    ).exists():
        raise FileExistsError("Attempt exists; never overwrite an earlier run")
    if stop_at is not None and not 0 <= step < stop_at < budget:
        raise ValueError(
            "Milestone must be ahead of the checkpoint and below the full budget"
        )
    plan = dict(
        schema="cw-full-training-plan-v2",
        experiment=experiment,
        attempt=attempt,
        experiment_path=str(p),
        resume=resume,
        start_step=step,
        target_updates=budget,
        stop_at=stop_at,
        contract=contract,
        training_complete=step >= budget,
        acceptance_sha256=file_hash(acceptance) if acceptance is not None else None,
        runtime_sha256=file_hash(Path(__file__)),
        launchers={
            name: file_hash(ROOT / "slurm" / name)
            for name in ("cw_resume.sbatch", "cw_existing_allocation.sh")
        },
        slurm_job_id=allocation or os.environ.get("SLURM_JOB_ID"),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Plan already exists")
    write_json(output, plan)
    print(
        f"resume_step={step} stop_at={stop_at} full_budget={budget}",
        flush=True,
    )
    return plan


def run(plan_path, stop_file):
    from cw_diffusion.workflow import config_at
    from cw_diffusion.checkpoint import source_identity, environment_identity
    from cw_diffusion.cli import main as native_main

    plan = read_json(plan_path)
    p, _ = config_at(plan["experiment"])
    if (
        plan["runtime_sha256"] != file_hash(Path(__file__))
        or any(
            sha != file_hash(ROOT / "slurm" / name)
            for name, sha in plan["launchers"].items()
        )
        or (
            plan["slurm_job_id"] is not None
            and plan["slurm_job_id"] != os.environ.get("SLURM_JOB_ID")
        )
        or plan["contract"]["sources"] != source_identity()
        or plan["contract"]["environment"] != environment_identity()
    ):
        raise ValueError("Runtime or frozen experiment changed after preflight")
    if plan["training_complete"]:
        print("Declared 10-epoch trajectory is already complete", flush=True)
        if int(os.environ.get("RANK", "0")) == 0:
            metadata = verify_checkpoint(plan["resume"], plan["contract"])
            write_json(
                Path(plan_path).parent / "completion.json",
                dict(
                    complete=True,
                    checkpoint=plan["resume"],
                    progress=metadata["progress"],
                    stop_reason="already_complete",
                    full_training_complete=True,
                    plan_sha256=file_hash(plan_path),
                ),
            )
        return
    argv = sys.argv
    try:
        sys.argv = [
            "mvwd cw",
            "train",
            plan["experiment"],
            plan["attempt"],
            "--stop-file",
            stop_file,
        ]
        if plan["resume"] is not None:
            sys.argv.extend(("--resume", plan["resume"]))
        if plan["stop_at"] is not None:
            sys.argv.extend(("--stop-at", str(plan["stop_at"])))
        native_main()
    finally:
        sys.argv = argv
    if int(os.environ.get("RANK", "0")) == 0:
        output = p / "training" / plan["attempt"]
        paths = [
            output / name
            for name in ("final", "interrupted")
            if (output / name / "metadata.json").exists()
        ]
        if len(paths) != 1:
            raise RuntimeError("No unique final complete batch checkpoint")
        metadata = verify_checkpoint(paths[0], plan["contract"])
        write_json(
            Path(plan_path).parent / "completion.json",
            dict(
                complete=True,
                checkpoint=str(paths[0]),
                progress=metadata["progress"],
                stop_requested=Path(stop_file).exists(),
                full_training_complete=metadata["progress"]["step"]
                >= plan["target_updates"],
                plan_sha256=file_hash(plan_path),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan")
    a.add_argument("experiment")
    a.add_argument("attempt")
    a.add_argument("--output", required=True)
    a.add_argument("--allow-fresh", action="store_true")
    a.add_argument("--allocation")
    a.add_argument("--stop-at", type=int)
    a.add_argument("--acceptance", help="Matching four-GPU validation.json")
    a = sub.add_parser("run")
    a.add_argument("--plan", required=True)
    a.add_argument("--stop-file", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        create_plan(
            args.experiment,
            args.attempt,
            args.output,
            args.allow_fresh,
            args.allocation,
            args.acceptance,
            args.stop_at,
        )
    else:
        run(args.plan, args.stop_file)


if __name__ == "__main__":
    main()
