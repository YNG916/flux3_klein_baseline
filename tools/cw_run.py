"""Detached interactive experiment entry for initialization, training and paired review."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from cw_diffusion.workflow import EXPERIMENTS, ROOT, config_at, initialize
from flux_mvwd.common import file_hash, read_json, write_json
from tools.cw_batch_runtime import acceptance_matches
from tools.cw_milestones import Milestones


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def experiment_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a simple experiment name")
    return EXPERIMENTS / name


def compute_node(job):
    if not job.isdecimal():
        raise ValueError("Provide the numeric ID of an existing four-H100 allocation")
    node = subprocess.check_output(
        ("squeue", "-h", "-j", job, "--me", "-t", "RUNNING", "-o", "%N"),
        text=True,
    ).strip()
    if not re.fullmatch(r"[A-Za-z0-9.-]+", node):
        raise RuntimeError(f"No running single-node allocation found for {job}")
    return node.split(".")[0]


def running_job(job):
    return subprocess.run(
        ("squeue", "-h", "-j", str(job), "--me", "-t", "RUNNING", "-o", "%i"),
        text=True,
        capture_output=True,
    ).stdout.strip() == str(job)


def active_controller(root):
    # The Lustre flock may be node-local. A live Slurm attempt is also a guard
    # when moving the control session to a different host.
    for path in (root / "steps").glob("*.json"):
        step = read_json(path)
        if (
            step.get("status") == "running"
            and step.get("argv", [None, None])[1:2]
            in (["train"], ["infer"], ["eval"], ["review"])
            and step.get("SLURM_JOB_ID")
            and running_job(step["SLURM_JOB_ID"])
        ):
            return True
    path = root / "reports" / "milestones" / "controller.lock"
    if path.exists():
        with path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def latest_launch(root):
    records = sorted((root / "reports" / "launches").glob("*.json"))
    return read_json(records[-1]) if records else None


def start(args):
    node = compute_node(args.job_id)
    current = socket.gethostname().split(".")[0]
    if node != current:
        raise RuntimeError(
            f"Run this command inside allocation {args.job_id} on {node}; current host is {current}"
        )
    root = experiment_path(args.experiment)
    if root.exists():
        config_at(args.experiment)
    else:
        initialize(args.experiment, args.config)
    if active_controller(root):
        print(
            f"Experiment {args.experiment} already has an active milestone controller."
        )
        return
    if not (root / "reports").is_dir():
        raise ValueError("Missing initialized experiment reports")
    stamp = str(time.time_ns())
    name = f"interactive_{args.job_id}_{stamp}"
    receipts = root / "reports" / "launches"
    receipts.mkdir(exist_ok=True)
    path = receipts / f"{stamp}_{args.job_id}.json"
    logfile = root / "logs" / f"{name}.log"
    tmux_socket = f"cw-{args.job_id}"
    target = f"={args.experiment}"
    tmux = ("tmux", "-L", tmux_socket)
    env = {k: v for k, v in os.environ.items() if k != "TMUX"}
    if (
        subprocess.run(
            (*tmux, "has-session", "-t", target), capture_output=True, env=env
        ).returncode
        == 0
    ):
        print(f"Existing tmux session {args.experiment} on {node}.")
        return
    record = {
        "experiment": args.experiment,
        "job_id": args.job_id,
        "node": node,
        "tmux_socket": tmux_socket,
        "tmux_session": args.experiment,
        "log": str(logfile),
        "recipe": str(Path(args.config).resolve(strict=True)),
        "training_manifest_sha256": file_hash(root / "manifest.json"),
        "command": ["./mvwd", "cw", "run", "start", args.job_id, args.experiment],
        "created_utc": utc_now(),
        "status": "starting",
    }
    write_json(path, record)
    try:
        subprocess.run(
            (
                *tmux,
                "new-session",
                "-d",
                "-s",
                args.experiment,
                "-c",
                str(ROOT),
                str(ROOT / "mvwd"),
                "cw",
                "run",
                "_worker",
                str(path),
            ),
            cwd=ROOT,
            env=env,
            check=True,
        )
    except Exception:
        write_json(path, {**record, "status": "launch_failed", "ended_utc": utc_now()})
        raise
    print(
        f"Detached tmux session {args.experiment} on {node}, allocation {args.job_id}"
    )
    print(f"Log {logfile}")


def find_acceptance(root, config):
    manifest = read_json(root / "manifest.json")
    reports = sorted(
        (EXPERIMENTS.parent / "verification").glob("*/validation.json"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for report in reports:
        if acceptance_matches(read_json(report), manifest, config):
            return report
    return None


def worker(receipt):
    record = read_json(receipt)
    with Path(record["log"]).open("a", buffering=1) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
        status = "failed"
        try:
            if compute_node(record["job_id"]) != socket.gethostname().split(".")[0]:
                raise RuntimeError("The controller must run on its allocation node")
            root, config = config_at(record["experiment"])
            if file_hash(root / "manifest.json") != record["training_manifest_sha256"]:
                raise ValueError("Frozen experiment manifest changed after tmux launch")
            lock_dir = EXPERIMENTS.parent / "allocations"
            lock_dir.mkdir(exist_ok=True)
            with (lock_dir / f"{record['job_id']}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if active_controller(root):
                    raise RuntimeError(
                        "Experiment already has an active milestone controller"
                    )
                write_json(receipt, {**record, "status": "running"})
                acceptance = find_acceptance(root, config)
                if acceptance is None:
                    recipe = Path(record["recipe"])
                    manifest = read_json(root / "manifest.json")
                    if file_hash(recipe) != manifest["recipe_sha256"]:
                        raise ValueError(
                            "Supply the frozen recipe with --config for CUDA acceptance"
                        )
                    output = (
                        EXPERIMENTS.parent
                        / "verification"
                        / f"{record['job_id']}_{time.time_ns()}"
                    )
                    subprocess.run(
                        (
                            "bash",
                            "slurm/cw_existing_allocation.sh",
                            record["job_id"],
                            "validate-gpu-ddp",
                            "--config",
                            str(recipe),
                            "--output",
                            str(output),
                        ),
                        cwd=ROOT,
                        check=True,
                    )
                    acceptance = output / "validation.json"
                record["acceptance"] = str(acceptance)
                write_json(receipt, {**record, "status": "running"})
                controls = argparse.Namespace(
                    job_id=record["job_id"],
                    experiment=record["experiment"],
                    acceptance=acceptance,
                )
                milestones = Milestones(controls)
                milestones.run()
                target = milestones.contract["target_updates"]
                formal_report = milestones.control / f"step_{target:05d}.json"
                status = "complete" if formal_report.exists() else "awaiting_allocation"
        finally:
            write_json(receipt, {**record, "status": status, "ended_utc": utc_now()})


def status(name):
    root, _ = config_at(name)
    checkpoints = []
    for path in (root / "training").glob("*/*/metadata.json"):
        info = read_json(path)
        if info.get("complete"):
            checkpoints.append((info["progress"]["step"], str(path.parent)))
    own = latest_launch(root)
    logs = sorted(
        (root / "training").glob("*/loss.jsonl"), key=lambda p: p.stat().st_mtime_ns
    )
    progress = None
    if logs:
        # Keep the most recent complete optimizer log even while the next record is appended.
        lines = logs[-1].read_text().splitlines()
        for line in reversed(lines):
            try:
                progress = json.loads(line)
            except json.JSONDecodeError:
                continue
            break
    reports = root / "reports" / "milestones"
    print(
        json.dumps(
            {
                "experiment": name,
                "active_controller": active_controller(root),
                "current_update": progress["step"] if progress else 0,
                "last_checkpoint": max(checkpoints) if checkpoints else None,
                "completed_reviews": [
                    str(p) for p in sorted(reports.glob("step_*.json"))
                ],
                "launch": own,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def show_logs(name, lines):
    root, _ = config_at(name)
    launch = latest_launch(root)
    log = Path(launch["log"]) if launch else None
    if log is None or not log.exists():
        raise FileNotFoundError("No experiment controller log found yet")
    subprocess.run(("tail", "-n", str(lines), str(log)), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser(
        "start", help="Start or resume in a detached tmux on the allocation node"
    )
    launch.add_argument("job_id")
    launch.add_argument("experiment")
    launch.add_argument("--config", type=Path, default=ROOT / "configs/cw/full.json")
    inspect = sub.add_parser(
        "status", help="Show durable progress and completed reviews"
    )
    inspect.add_argument("experiment")
    logs = sub.add_parser("logs", help="Read the latest log and exit")
    logs.add_argument("experiment")
    logs.add_argument("--lines", type=int, default=40)
    child = sub.add_parser("_worker", help=argparse.SUPPRESS)
    child.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.action == "start":
        start(args)
    elif args.action == "status":
        status(args.experiment)
    elif args.action == "logs":
        show_logs(args.experiment, args.lines)
    else:
        worker(args.receipt)


if __name__ == "__main__":
    main()
