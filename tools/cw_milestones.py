"""Run exact-checkpoint CW reviews in order on one explicitly supplied allocation."""

import argparse
from datetime import datetime
import fcntl
from html import escape
import json
import math
import os
from pathlib import Path
import subprocess
import time

from cw_diffusion.checkpoint import training_contract
from cw_diffusion.workflow import ROOT, config_at, open_group_cache
from flux_mvwd.common import file_hash, read_json, within, write_json
from flux_mvwd.data import Level1Data
from flux_mvwd.selection import make_selection
from tools.cw_batch_runtime import verify_checkpoint

VALIDATION_MODES = {
    100: ("full",),
    500: ("full", "no-feedback"),
    1000: ("full", "read-only", "no-geometry"),
    2325: ("full", "no-feedback", "read-only"),
}


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def matching_checkpoint(root, contract, step=None):
    candidates = []
    for path in (root / "training").glob("*/*/metadata.json"):
        metadata = read_json(path)
        if not metadata.get("complete"):
            continue
        if metadata["contract"] != contract:
            raise ValueError(f"{path} contains a foreign complete checkpoint")
        saved_step = metadata["progress"]["step"]
        if step is None or saved_step == step:
            candidates.append((saved_step, path.stat().st_mtime_ns, path.parent))
    return max(candidates) if candidates else (0, 0, None)


def startup_health(root):
    steps = {}
    for path in sorted(
        (root / "training").glob("*/loss.jsonl"), key=lambda p: p.stat().st_mtime_ns
    ):
        for row in read_rows(path):
            if row["step"] <= 10:
                steps[row["step"]] = row
            else:
                break
    if set(steps) != set(range(1, 11)):
        raise ValueError("Missing first ten optimizer updates")
    for row in steps.values():
        if not all(
            math.isfinite(row[key])
            for key in ("loss", "gradient_norm", "peak_allocated_gib")
        ):
            raise FloatingPointError("Nonfinite first-ten health metric")
    return {
        "updates": [steps[i] for i in sorted(steps)],
        "rank0_peak_allocated_gib": max(
            x["peak_allocated_gib"] for x in steps.values()
        ),
        "gradient_norm_min": min(x["gradient_norm"] for x in steps.values()),
        "gradient_norm_max": max(x["gradient_norm"] for x in steps.values()),
    }


def prediction_index(root, *, with_trace):
    metadata = read_json(root / "metadata.json")
    if not metadata["complete"] or metadata["ground_truth_loaded"] is not False:
        raise ValueError(f"Unfinished or non-GT-free prediction {root}")
    queries, traces = {}, set()
    for row in read_rows(root / "predictions.jsonl"):
        key = (row["episode_id"], row["frame_index"], row["robot_id"])
        path = within(root, row["path"])
        if key in queries or file_hash(path) != row["sha256"]:
            raise ValueError(f"Bad prediction receipt for {key}")
        details = read_json(path.with_suffix(".generation.json"))
        queries[key] = (row["seed"], details["prompt"], row["sha256"])
        if with_trace:
            trace = within(root, row["world_rollout_path"])
            if trace not in traces and file_hash(trace) != row["world_rollout_sha256"]:
                raise ValueError(f"Changed rollout receipt {trace}")
            traces.add(trace)
    if len(queries) != metadata["view_count"]:
        raise ValueError("Prediction count differs")
    if not with_trace:
        return queries, {}
    values = [row for p in sorted(traces) for row in read_json(p)["trace"]]
    if len(values) != len(traces) * 22 or any(
        {(r["step"], r["cfg_branch"]) for r in read_json(p)["trace"]}
        != {(t, b) for t in (1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 50) for b in (0, 1)}
        for p in traces
    ):
        raise ValueError("Expected complete 50-step CFG rollout traces")
    fields = (
        "max_read_residual_ratio",
        "max_effective_read_ratio",
        "max_memory_residual_ratio",
        "max_geometry_displacement_m",
        "max_mvs_confidence",
        "mean_appearance_confidence",
    )
    if any(not math.isfinite(row[field]) for row in values for field in fields):
        raise FloatingPointError("Nonfinite rollout trace")
    statistics = {
        **{field: max(row[field] for row in values) for field in fields},
        "traces_with_effective_feedback": sum(
            row["max_effective_read_ratio"] > 0 for row in values
        ),
        "trace_entries": len(values),
    }
    return queries, statistics


def same_queries(left, right):
    return {k: v[:2] for k, v in left.items()} == {k: v[:2] for k, v in right.items()}


def metric_support(path):
    views = {
        (x["episode_id"], x["seed"], *x["unit"])
        for x in read_rows(path / "per_query.jsonl")
    }
    pairs = {
        (
            x["episode_id"],
            x["seed"],
            tuple(map(tuple, x["unit"])),
            (x.get("gtwarp_details") or {}).get("forward_pixels"),
            (x.get("gtwarp_details") or {}).get("backward_pixels"),
        )
        for x in read_rows(path / "per_pair.jsonl")
    }
    return views, pairs


def compare_metrics(metrics):
    """Report only comparisons on identical query, pair and metric support."""
    outputs = {}
    anchor = None
    for name, folder in metrics.items():
        result = read_json(folder / "metrics.json")
        identity = (
            result["metric_source_sha256"],
            result["backends"],
            metric_support(folder),
        )
        if anchor is None:
            anchor = identity
        if identity != anchor:
            raise ValueError(f"Evaluation support or metric backend differs for {name}")
        outputs[name] = {k: v["mean"] for k, v in result["metrics"].items()}
    return outputs


class Milestones:
    def __init__(self, args):
        self.args = args
        self.root, config = config_at(args.experiment)
        self.baseline = Path(config["baseline_experiment"])
        self.control = self.root / "reports" / "milestones"
        self.control.mkdir(exist_ok=True)
        self.selection = self.control / "val_selection.json"
        self.expanded_selection = self.control / "epoch1_balanced_val_selection.json"
        self.contract = training_contract(
            self.root,
            config["training"],
            open_group_cache(self.root, config, "train"),
            open_group_cache(self.root, config, "val"),
        )

    def pin_plan(self):
        source = self.baseline / "selections/final_val3_20261026/selection.json"
        selection = read_json(source)
        if self.selection.exists() and read_json(self.selection) != selection:
            raise ValueError("Pinned validation selection changed")
        if not self.selection.exists():
            write_json(self.selection, selection)
        data = Level1Data(read_json(self.root / "baseline_config.json"), "val")
        expanded = make_selection(
            data,
            episodes_per_scene=5,
            seed=42,
            scene_count=min(12, len({r["scene"] for r in data.records})),
        )
        if self.expanded_selection.exists():
            if read_json(self.expanded_selection) != expanded:
                raise ValueError("Pinned epoch-one validation selection changed")
        else:
            write_json(self.expanded_selection, expanded)
        plan = dict(
            selection_sha256=file_hash(self.selection),
            epoch1_selection_sha256=file_hash(self.expanded_selection),
            experiment_manifest_sha256=self.contract["experiment_manifest_sha256"],
            exact_validation_steps={
                "10": ["health"],
                **{str(k): list(v) for k, v in VALIDATION_MODES.items()},
            },
            final_step=self.contract["target_updates"],
            final_seeds=[42, 43, 44],
        )
        path = self.control / "milestone_plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Milestone evaluation protocol changed")
        if not path.exists():
            write_json(path, plan)

    def has_time(self, minutes):
        result = subprocess.check_output(
            ("squeue", "-h", "-j", self.args.job_id, "-t", "RUNNING", "-o", "%e"),
            cwd=ROOT,
            text=True,
        ).strip()
        return (
            bool(result)
            and (
                datetime.fromisoformat(result).astimezone()
                - datetime.now().astimezone()
            ).total_seconds()
            >= minutes * 60
        )

    def launch(self, *args):
        subprocess.run(
            (
                "bash",
                "slurm/cw_existing_allocation.sh",
                self.args.job_id,
                *map(str, args),
            ),
            cwd=ROOT,
            check=True,
        )

    def ensure_checkpoint(self, step):
        _, _, checkpoint = matching_checkpoint(self.root, self.contract, step)
        if checkpoint is None:
            latest, _, _ = matching_checkpoint(self.root, self.contract)
            if latest > step:
                raise ValueError(f"The trajectory passed unsaved milestone {step}")
            if not self.has_time(20):
                return None
            args = ["train-full", self.args.experiment, self.args.acceptance]
            if step < self.contract["target_updates"]:
                args.append(step)
            self.launch(*args)
            _, _, checkpoint = matching_checkpoint(self.root, self.contract, step)
        if checkpoint is not None:
            verify_checkpoint(checkpoint, self.contract)
        return checkpoint

    def infer(self, checkpoint, label, mode, split, seed, selection=None):
        parent = self.root / "predictions"
        attempt = label
        directory = parent / label
        extras = []
        prior = sorted(parent.glob(f"{label}*"), key=lambda p: p.stat().st_mtime_ns)
        for previous in reversed(prior):
            metadata = previous / "metadata.json"
            if not metadata.exists():
                continue
            current = read_json(metadata)
            if (
                current["world_mode"] != mode
                or current["base_seed"] != seed
                or current["dataset"]["split"] != split
                or current["method_checkpoint_sha256"]
                != file_hash(checkpoint / "metadata.json")
            ):
                raise ValueError(
                    "Saved milestone prediction belongs to a different intervention"
                )
            if current["complete"]:
                return previous
            directory = previous
            extras += ["--resume-predictions", directory]
            break
        if (self.root / "steps" / f"{attempt}.json").exists():
            attempt = f"{label}_{time.time_ns()}"
            if not extras:
                directory = parent / attempt
        if split == "val":
            extras += ["--selection", selection or self.selection]
        self.launch(
            "infer",
            self.args.experiment,
            attempt,
            "--checkpoint",
            checkpoint,
            "--world-mode",
            mode,
            "--split",
            split,
            "--seed",
            seed,
            *extras,
        )
        return directory

    def evaluate(self, paths, label, preview):
        candidates = sorted((self.root / "evaluations").glob(f"{label}*"))
        for path in candidates:
            if (path / "metrics.json").exists():
                result = read_json(path / "metrics.json")
                expected = [read_json(p / "metadata.json") for p in paths]
                if (
                    result["preview"] == preview
                    and result["prediction_metadata"] == expected
                ):
                    return path
        attempt = (
            label
            if not (self.root / "steps" / f"{label}.json").exists()
            else f"{label}_{time.time_ns()}"
        )
        self.launch(
            "eval",
            self.args.experiment,
            attempt,
            "--predictions",
            *paths,
            *(("--preview",) if preview else ()),
        )
        return self.root / "evaluations" / attempt

    def gallery(self, prediction, label):
        if not (prediction / "index.html").exists():
            attempt = f"{label}_review_{time.time_ns()}"
            subprocess.run(
                (
                    "./mvwd",
                    "cw",
                    "review",
                    self.args.experiment,
                    attempt,
                    "--predictions",
                    str(prediction),
                ),
                cwd=ROOT,
                check=True,
            )
        return str(prediction / "index.html")

    def paired_gallery(self, step, directories):
        path = self.control / f"step_{step:05d}_gallery.html"
        rows = {
            label: {
                (r["episode_id"], r["frame_index"], r["robot_id"]): within(
                    folder, r["path"]
                )
                for r in read_rows(folder / "predictions.jsonl")
            }
            for label, folder in directories.items()
        }
        scenes = {x["id"]: x["scene"] for x in read_json(self.selection)["episodes"]}
        ordered = sorted(rows["FLUX"], key=lambda k: (scenes[k[0]], *k[1:]))
        lines = [
            '<meta charset="utf-8">',
            f"<title>CW update {step} validation</title>",
            "<style>img{width:min(360px,100%)}td{vertical-align:middle}</style>",
            f"<h1>Update {step} · seed 42 · paired validation</h1>",
            "<table><tr><th>Query</th>"
            + "".join(f"<th>{escape(name)}</th>" for name in rows)
            + "</tr>",
        ]
        for key in ordered:
            episode, frame, robot = key
            lines.append(
                f"<tr><td>{escape(scenes[episode])}<br>Frame {frame}, Robot {robot}</td>"
            )
            for images in rows.values():
                target = escape(os.path.relpath(images[key], path.parent), quote=True)
                lines.append(
                    f'<td><a href="{target}"><img src="{target}" loading="lazy"></a></td>'
                )
            lines.append("</tr>")
        lines.append("</table>")
        temporary = path.with_suffix(".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(path)
        return str(path)

    def validation(self, step, checkpoint):
        reference = self.baseline / "predictions/final_val3_seed42_20261026"
        baseline_queries, _ = prediction_index(reference, with_trace=False)
        metrics = {
            "FLUX": self.baseline / "evaluations/final_val3_metrics_20261026",
        }
        modes, directories, query_sets = {}, {"FLUX": reference}, {}
        for mode in VALIDATION_MODES[step]:
            label = f"s{step:05d}_val42_{mode}"
            prediction = self.infer(checkpoint, label, mode, "val", 42)
            queries, trace = prediction_index(prediction, with_trace=True)
            if len(queries) != 18 or not same_queries(queries, baseline_queries):
                raise ValueError(
                    "Milestone views, seeds or captions differ from the frozen baseline preview"
                )
            if mode == "no-feedback" and trace["max_effective_read_ratio"] != 0:
                raise ValueError(
                    "Feedback suppression did not zero actual token injection"
                )
            if (
                mode in ("no-geometry", "read-only")
                and trace["max_geometry_displacement_m"] != 0
            ):
                raise ValueError("Frozen geometry changed")
            directories[mode] = prediction
            query_sets[mode] = queries
            modes[mode] = {
                "rollout": trace,
                "pixel_identical_pngs_to_flux": sum(
                    v[2] == baseline_queries[k][2] for k, v in queries.items()
                ),
                "gallery": self.gallery(prediction, label),
            }
            if step >= 500:
                metrics[mode] = self.evaluate(
                    [prediction], label + "_metrics", preview=True
                )
        for mode, queries in query_sets.items():
            modes[mode]["changed_pngs_vs_full"] = sum(
                row[2] != query_sets["full"][key][2] for key, row in queries.items()
            )
        report = {
            "views": 18,
            "preview": True,
            "modes": modes,
            "paired_gallery": self.paired_gallery(step, directories),
            "metrics": compare_metrics(metrics) if step >= 500 else {},
        }

        if step == 2325:
            label = "s02325_val42_expanded_full"
            prediction = self.infer(
                checkpoint, label, "full", "val", 42, self.expanded_selection
            )
            queries, trace = prediction_index(prediction, with_trace=True)
            result = self.evaluate([prediction], label + "_metrics", preview=True)
            report["expanded"] = {
                "views": len(queries),
                "scenes": len(
                    {r["scene"] for r in read_json(self.expanded_selection)["episodes"]}
                ),
                "metrics": read_json(result / "metrics.json")["metrics"],
                "rollout": trace,
                "gallery": self.gallery(prediction, label),
            }
        return report

    def formal(self, checkpoint):
        seed_paths = [
            self.infer(checkpoint, f"final_test{seed}_full", "full", "test", seed)
            for seed in (42, 43, 44)
        ]
        candidate = self.evaluate(seed_paths, "final_test_four_metrics", preview=False)
        baseline = self.baseline / "evaluations/formal_test_four_metrics_a000"
        for path in (baseline, candidate):
            if not read_json(path / "metrics.json")["benchmark_ready"]:
                raise ValueError(f"Formal report is incomplete at {path}")
        return {
            "preview": False,
            "seeds": [42, 43, 44],
            "metrics": compare_metrics({"FLUX": baseline, "CW v2": candidate}),
        }

    def run(self):
        with (self.control / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.pin_plan()
            target = self.contract["target_updates"]
            for step in (10, *VALIDATION_MODES, target):
                receipt = self.control / f"step_{step:05d}.json"
                if receipt.exists():
                    continue
                checkpoint = self.ensure_checkpoint(step)
                if checkpoint is None or (step != 10 and not self.has_time(25)):
                    print(
                        f"Paused before review of step {step}, resume with a later allocation",
                        flush=True,
                    )
                    return
                if step == 10:
                    report = startup_health(self.root)
                elif step == target:
                    report = self.formal(checkpoint)
                else:
                    report = self.validation(step, checkpoint)
                write_json(
                    receipt,
                    {
                        "complete": True,
                        "step": step,
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": file_hash(checkpoint / "metadata.json"),
                        **report,
                    },
                )
                print(f"Completed checkpoint review {step} at {receipt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("experiment")
    parser.add_argument("acceptance", type=Path)
    args = parser.parse_args()
    if not args.job_id.isdecimal():
        parser.error("Provide the numeric ID of an existing four-H100 allocation")
    args.acceptance = args.acceptance.resolve(strict=True)
    Milestones(args).run()


if __name__ == "__main__":
    main()
