"""Run a CW preview on the exact frozen selection of an existing FLUX val run."""

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

from cw_diffusion import data as cw_data
from cw_diffusion.checkpoint import file_hash
from cw_diffusion.workflow import config_at
from flux_mvwd.common import read_json, sample_seed, within
from flux_mvwd.data import Level1Data


def prediction_keys(directory, metadata):
    if not metadata["complete"] or metadata["ground_truth_loaded"] is not False:
        raise ValueError(f"Expected complete GT-free predictions: {directory}")
    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text().splitlines()]
    keys = {(r["episode_id"], r["frame_index"], r["robot_id"], r["seed"]) for r in rows}
    if len(keys) != len(rows) or len(keys) != metadata["view_count"]:
        raise ValueError(f"Duplicate or missing views: {directory}")
    for row in rows:
        if file_hash(within(directory, row["path"])) != row["sha256"]:
            raise ValueError(f"Prediction checksum mismatch: {row['path']}")
    return keys


def reference_conditions(directory):
    result = {}
    for line in (directory / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        path = within(directory, row["path"]).with_suffix(".generation.json")
        sidecar = read_json(path)
        if sidecar["ground_truth_loaded"] is not False:
            raise ValueError(f"Generation sidecar is not GT-free: {path}")
        key = (row["episode_id"], row["frame_index"], row["robot_id"])
        result[key] = sidecar
    return result


def check(experiment, checkpoint, reference, selection):
    root, config = config_at(experiment)
    baseline = read_json(root / "baseline_config.json")
    state = read_json(checkpoint / "metadata.json")
    if not state["complete"] or state["contract"]["config_sha256"] != file_hash(root / "config.json"):
        raise ValueError("CW checkpoint is incomplete or belongs to a different experiment")
    if file_hash(checkpoint / "model.pt") != state["files"]["model.pt"]:
        raise ValueError("CW model checksum mismatch")
    metadata = read_json(reference / "metadata.json")
    seed = metadata["base_seed"]
    selected_loader = partial(Level1Data, selection=selection)
    with patch.object(cw_data, "Level1Data", selected_loader):
        selected = cw_data.CanonicalDataset(baseline, "val")
    provenance = selected.data.provenance()
    if metadata["config"] != baseline or metadata["dataset"] != provenance:
        raise ValueError("FLUX prediction configuration or validation selection differs")
    if metadata["lora_sha256"] != file_hash(Path(config["baseline_checkpoint"]) / "lora.safetensors"):
        raise ValueError("Reference predictions did not use this experiment's initial LoRA")
    keys = {
        (group["episode_id"], group["frame_index"], robot,
         sample_seed(seed, provenance["release_id"], group["episode_id"],
                     group["frame_index"], [robot], baseline["mode"]))
        for group in selected.groups for robot in baseline["robots"]
    }
    if keys != prediction_keys(reference, metadata):
        raise ValueError("CW preview and existing FLUX queries or per-view seeds differ")
    caption_directory = Path(config["baseline_experiment"]) / "captions/val"
    caps = read_json(caption_directory / "manifest.json")
    if not caps["complete"] or caps["ground_truth_loaded"] is not False:
        raise ValueError("Validation requires complete GT-free captions")
    caption_rows = {
        (r["query"]["episode_id"], r["query"]["frame_index"], r["query"]["robots"][0]): r
        for r in caps["samples"]
    }
    for key, sidecar in reference_conditions(reference).items():
        caption_row = caption_rows[key]
        path = within(caption_directory, caption_row["path"])
        cap = read_json(path)
        if file_hash(path) != caption_row["files"][caption_row["path"]]:
            raise ValueError(f"Validation caption checksum differs for {key}")
        if cap["ground_truth_loaded"] is not False or any(
            cap[field] != sidecar[field] for field in ("prompt", "input_sha256")
        ):
            raise ValueError(f"Validation caption or input differs from FLUX for {key}")
    return selected_loader, keys, {
        "preview": True,
        "checkpoint_step": state["progress"]["step"],
        "checkpoint_metadata_sha256": file_hash(checkpoint / "metadata.json"),
        "reference_metadata_sha256": file_hash(reference / "metadata.json"),
        "selection_sha256": provenance["selection_sha256"],
        "base_seed": seed,
        "views": len(keys),
        "reference_prompts_and_input_hashes_match": True,
        "episodes_by_scene": dict(Counter(r["scene"] for r in selected.data.records)),
    }


def compare(reference_metrics, cw_metrics):
    reference = read_json(reference_metrics)
    cw = read_json(cw_metrics)
    if cw["metric_source_sha256"] != reference["metric_source_sha256"] or cw["backends"] != reference["backends"]:
        raise ValueError("Metric code or backends differ")
    result = {}
    for name in ("psnr", "lpips", "mv_gtwarp_dino"):
        base_metric, cw_metric = reference["metrics"][name], cw["metrics"][name]
        base_rows = {r["episode_id"]: r for r in base_metric["episodes"]}
        cw_rows = {r["episode_id"]: r for r in cw_metric["episodes"]}
        if base_rows.keys() != cw_rows.keys() or any(
            base_rows[key]["units_per_seed"] != cw_rows[key]["units_per_seed"] for key in base_rows
        ):
            raise ValueError(f"Episode or metric support differs for {name}")
        result[name] = {
            "flux": base_metric["mean"],
            "cw": cw_metric["mean"],
            "delta_cw_minus_flux": cw_metric["mean"] - base_metric["mean"],
            "episode_deltas": {key: cw_rows[key]["mean"] - base_rows[key]["mean"] for key in sorted(base_rows)},
        }
    return result


def disable_feedback_for_preview(stack, inference):
    """Bypass world feedback while retaining the trained CW LoRA and sampler."""
    from torch import nn
    from cw_diffusion import prediction_store

    original_build = inference.build_system
    original_store = prediction_store.PredictionStore

    def build_without_feedback(*args):
        model = original_build(*args)
        forward = model.dit.forward
        empty_feedback = nn.ModuleDict()

        def forward_without_feedback(packed, context):
            # Keep all checkpoint keys available for the frozen load_model check.
            with patch.object(model.dit, "feedback", empty_feedback):
                return forward(packed, context)

        model.dit.forward = forward_without_feedback
        return model

    def store_without_feedback(root, metadata, **kwargs):
        return original_store(root, {
            **metadata,
            "cross_view_exchange": False,
            "generation_mode": "cw-lora-native-streams-feedback-disabled",
            "memory_scope": "world-state-not-read-by-dit",
            "diagnostic_only": True,
            "preview_runner_sha256": file_hash(Path(__file__)),
        }, **kwargs)

    stack.enter_context(patch.object(inference, "build_system", build_without_feedback))
    stack.enter_context(patch.object(prediction_store, "PredictionStore", store_without_feedback))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--name", help="Generate on the current GPU allocation if supplied")
    parser.add_argument("--no-feedback", action="store_true", help="Run the same checkpoint without feedback")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("FLUX_METRICS", "CW_METRICS"))
    args = parser.parse_args()
    loader, keys, plan = check(args.experiment, args.checkpoint, args.reference, args.selection)
    if args.name:
        if Path(args.name).name != args.name or args.name in (".", ".."):
            parser.error("--name must be a simple run name")
        from cw_diffusion import inference

        # Scope the input selection to this preview. The frozen model/checkpoint contracts
        # and the original inference code still control all generation.
        with ExitStack() as stack:
            stack.enter_context(patch.object(cw_data, "Level1Data", loader))
            if args.no_feedback:
                disable_feedback_for_preview(stack, inference)
            inference.infer(args.experiment, args.name, args.checkpoint, split="val", seed=plan["base_seed"])
        if int(os.environ.get("RANK", "0")) == 0:
            root, _ = config_at(args.experiment)
            predictions = root / "predictions" / args.name
            if prediction_keys(predictions, read_json(predictions / "metadata.json")) != keys:
                raise ValueError("Generated queries or per-view seeds differ from FLUX")
            reference = reference_conditions(args.reference)
            for key, row in reference_conditions(predictions).items():
                if row["prompt"] != reference[key]["prompt"]:
                    raise ValueError(f"Generated prompt differs from FLUX for {key}")
    if args.compare:
        reference_meta = read_json(args.compare[0])["prediction_metadata"]
        cw_meta = read_json(args.compare[1])["prediction_metadata"]
        if reference_meta != [read_json(args.reference / "metadata.json")] or len(cw_meta) != 1:
            raise ValueError("Metrics do not identify the expected prediction sets")
        cw_run = args.compare[1].parent.name.removesuffix("_metrics")
        root, _ = config_at(args.experiment)
        predictions = root / "predictions" / cw_run
        saved = read_json(predictions / "metadata.json")
        if cw_meta != [saved] or saved.get("method_checkpoint_sha256") != plan["checkpoint_metadata_sha256"]:
            raise ValueError("CW metric identity does not match the preview checkpoint")
        if prediction_keys(predictions, saved) != keys:
            raise ValueError("Saved CW queries or per-view seeds differ from FLUX")
        plan["cross_view_exchange"] = saved["cross_view_exchange"]
        plan["delta"] = compare(*args.compare)
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
