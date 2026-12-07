from pathlib import Path
import torch
import pytest

from tools.cw_batch_runtime import create_plan, verify_checkpoint
from cw_diffusion.training import distributed_stop_requested
from cw_diffusion.checkpoint import save_checkpoint
from types import SimpleNamespace


def test_stop_request_synchronizes_signals_and_files(tmp_path):
    path = tmp_path / "STOP"
    acc = SimpleNamespace(device=torch.device("cpu"), reduce=lambda x, reduction: x)
    assert not distributed_stop_requested(acc, False, path)
    assert distributed_stop_requested(acc, True, path)
    path.touch()
    assert distributed_stop_requested(acc, False, path)
    path.unlink()

    def remote_rank_requested(value, reduction):
        assert reduction == "sum" and value.item() == 0
        return value.new_tensor(1)

    acc.reduce = remote_rank_requested
    assert distributed_stop_requested(acc, False, path)


def test_fresh_plan_requires_explicit_permission_and_never_uses_foreign_checkpoints(
    tmp_path, monkeypatch
):
    from cw_diffusion import workflow
    from flux_mvwd.common import write_json

    for folder in ["train", "val", "training", "steps"]:
        (tmp_path / folder).mkdir()
    for path in [
        "config.json",
        "manifest.json",
        "train/manifest.json",
        "val/manifest.json",
    ]:
        write_json(tmp_path / path, {})
    settings = {"world_size": 4, "accumulation": 4, "epochs": 10}
    monkeypatch.setattr(
        workflow, "config_at", lambda _: (tmp_path, {"training": settings})
    )

    class Cache:
        meta = {"complete": True, "full_split": True}

        def __init__(self, split):
            self.root = tmp_path / split

        def __len__(self):
            return 17

    monkeypatch.setattr(
        workflow, "open_group_cache", lambda _p, _c, split: Cache(split)
    )
    plan_path = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="No complete checkpoint"):
        create_plan("exp", "start", plan_path)
    assert not plan_path.exists()
    plan = create_plan("exp", "start", plan_path, allow_fresh=True, stop_at=10)
    assert plan["start_step"] == 0 and plan["resume"] is None
    assert plan["target_updates"] == 20 and plan["stop_at"] == 10
    foreign = tmp_path / "training/attempt/step/metadata.json"
    foreign.parent.mkdir(parents=True)
    write_json(foreign, {"complete": True, "contract": {}})
    with pytest.raises(ValueError, match="Foreign complete checkpoint"):
        create_plan("exp", "start", tmp_path / "again.json", allow_fresh=True)


def test_batch_checkpoint_verification_requires_complete_optimizer_and_rng(tmp_path):
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters())
    contract = dict(world_size=1, accumulation=1, padded_groups=10)
    progress = dict(step=2, epoch=0, cursor=2, global_groups_seen=2)
    acc = SimpleNamespace(
        is_main_process=True,
        process_index=0,
        device=torch.device("cpu"),
        unwrap_model=lambda x: x,
        wait_for_everyone=lambda: None,
    )
    path = tmp_path / "checkpoint"
    save_checkpoint(path, model, opt, progress, contract, acc, torch.Generator())
    assert verify_checkpoint(path, contract)["progress"] == progress
    with (path / "optimizer.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        verify_checkpoint(path, contract)


def test_batch_has_advance_warning_and_propagates_failure_status():
    text = (Path(__file__).resolve().parents[1] / "slurm/cw_resume.sbatch").read_text()
    assert "--signal=B:USR1@2700" in text
    assert "--time=2-00:00:00" in text
    assert 'exit "$child_status"' in text
    assert "Missing verified completion receipt" in text
