from tools import cw_run
from tools.cw_batch_runtime import acceptance_matches
from flux_mvwd.common import write_json


def test_running_slurm_attempt_guards_controller_across_hosts(tmp_path, monkeypatch):
    steps = tmp_path / "steps"
    steps.mkdir()
    path = steps / "train.json"
    old = {"status": "running", "SLURM_JOB_ID": "19", "argv": ["cw", "train"]}
    write_json(path, old)
    calls = []

    def running(job):
        calls.append(job)
        return job == "19"

    monkeypatch.setattr(cw_run, "running_job", running)
    assert cw_run.active_controller(tmp_path)
    assert calls == ["19"]
    write_json(path, {**old, "status": "completed"})
    assert not cw_run.active_controller(tmp_path)
    assert calls == ["19"]


def test_acceptance_reuse_requires_the_dense_test_and_exact_recipe():
    manifest = {"sources": {"world.py": "s"}, "environment": {}, "recipe_sha256": "r"}
    config = {"training": {"world_size": 4}}
    report = {
        "complete": True,
        "world_size": 4,
        "sources": manifest["sources"],
        "environment": {},
        "config_sha256": "r",
        "renderer_oracle": {"sparse_render_alpha_and_feature_parity": True},
        "dense_renderer": {"complete": True},
        "zero_adapter_max_velocity_error": 0.0,
        "ddp_max_gradient_norm_difference": 0.0,
    }
    assert acceptance_matches(report, manifest, config)
    assert not acceptance_matches({**report, "dense_renderer": {}}, manifest, config)
    assert not acceptance_matches(
        report, {**manifest, "recipe_sha256": "other"}, config
    )


def test_login_host_can_launch_tmux_for_another_gpu_node(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from flux_mvwd.common import read_json

    root = tmp_path / "run"
    for folder in ("reports", "logs"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text("{}")
    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}")
    monkeypatch.setattr(cw_run, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(cw_run, "compute_node", lambda _: "gpu123")
    monkeypatch.setattr(cw_run.socket, "gethostname", lambda: "login456")
    monkeypatch.setattr(cw_run, "config_at", lambda _: (root, {}))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1 if "has-session" in argv else 0)

    monkeypatch.setattr(cw_run.subprocess, "run", fake_run)
    cw_run.start(SimpleNamespace(job_id="19", experiment="run", config=recipe))
    record = read_json(next((root / "reports" / "launches").glob("*.json")))
    assert record["node"] == "gpu123"
    assert record["tmux_host"] == "login456"
    assert "new-session" in calls[-1] and "-d" in calls[-1]
