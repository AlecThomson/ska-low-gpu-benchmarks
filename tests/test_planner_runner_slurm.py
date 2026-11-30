from __future__ import annotations

import json
import sys

import pytest

from sksgpu.config import ConfigError
from sksgpu.planner import build_plan, sweep_points
from sksgpu.runner import RunContext, RunSpec, done_run_ids, execute, fill, group_by_dataset, shard

from .conftest import needs_array


def test_sweep_points_dedup_and_axes():
    tier = {
        "reference": {"array": "a", "bandwidth_hz": 1, "duration_s": 1, "n_src": 10, "beam": "x"},
        "sweeps": {"calibrate": {"n_src": [5, 10], "array": ["a", "b"]}},
    }
    pts = sweep_points(tier, "calibrate")
    assert len(pts) == 3  # reference (also n_src=10, array=a), n_src=5, array=b
    ref = pts[0]
    assert set(ref["_axes"]) == {"reference", "n_src", "array"}


def test_run_id_is_stable_and_location_independent():
    a = RunSpec("t", "tool", "cpu", {"n": 1}, ["x", "{ms}"])
    b = RunSpec("t", "tool", "cpu", {"n": 1}, ["y", "{other}"], container="c")
    assert a.run_id == b.run_id
    assert a.run_id != RunSpec("t", "tool", "gpu", {"n": 1}, ["x"]).run_id


def test_fill_placeholders():
    assert fill(["a={ms}", "{threads}"], {"ms": "/m", "threads": 4}) == ["a=/m", "4"]
    with pytest.raises(KeyError):
        fill(["{nope}"], {})


def test_shard_round_robin():
    groups = [("d0", []), ("d1", []), ("d2", [])]
    assert [g[0] for g in shard(groups, 0, 2)] == ["d0", "d2"]
    assert [g[0] for g in shard(groups, 1, 2)] == ["d1"]


@needs_array
def test_plan_smoke_tier(cfg, env_dirs):
    plan = build_plan(cfg, "S")
    s = plan.summary()
    assert s["datasets"] == 2
    assert {"calibrate", "predict", "gridding", "degridding", "kernel", "io", "beam"} <= set(s["by_task"])
    # Every beam model appears in the calibrate sweep.
    beams = {sp.params["beam"] for sp in plan.specs if sp.task == "calibrate"}
    assert beams == {"none", "analytic", "eep-grid", "eep-sph"}
    groups = group_by_dataset(plan.specs)
    assert groups[-1][0] is None  # dataset-free runs (OSKAR predict, beam) last
    # DP3's only CUDA solver is diagonal: its GPU runs must not ask for full-Jones.
    dp3 = [sp for sp in plan.specs if sp.task == "calibrate" and sp.tool == "dp3"]
    assert {sp.device for sp in dp3} == {"cpu", "gpu"}
    for sp in dp3:
        want = "diagonal" if sp.device == "gpu" else "fulljones"
        assert f"ddecal.mode={want}" in sp.argv and sp.params["solve_mode"] == want
    # hyperdrive's cpu image has no CUDA, and then no --cpu flag (clap rejects it).
    hd = [sp for sp in plan.specs if sp.tool.startswith("hyperdrive")]
    assert {sp.device for sp in hd} == {"cpu", "gpu"}
    assert not [sp for sp in hd if "--cpu" in sp.argv]


def test_execute_records_and_resume(tmp_path, cfg):
    spec = RunSpec(
        "unit", "python", "cpu", {"n": 1}, [sys.executable, "-c", "print('{{\"x\": 1.5}}')"], parser="json"
    )
    ctx = RunContext(
        cfg=cfg,
        results_file=tmp_path / "r.jsonl",
        log_dir=tmp_path / "logs",
        work_dir=tmp_path / "work",
        repeats=2,
        warmup=1,
    )
    recs = execute(spec, ctx, {})
    assert [r["warmup"] for r in recs] == [True, False, False]
    assert all(r["status"] == "ok" for r in recs)
    assert recs[-1]["internal"] == {"x": 1.5}
    assert spec.run_id in done_run_ids(ctx.results_file, 2)
    lines = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert len(lines) == 3


def test_execute_failure_is_recorded(tmp_path, cfg):
    spec = RunSpec("unit", "false", "cpu", {"n": 2}, [sys.executable, "-c", "import sys; sys.exit(3)"])
    ctx = RunContext(
        cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs", repeats=3, warmup=0
    )
    recs = execute(spec, ctx, {})
    assert len(recs) == 1 and recs[0]["status"] == "failed" and recs[0]["exit_code"] == 3


def test_slurm_array_requires_account(cfg, env_dirs, monkeypatch, tmp_path):
    from sksgpu.slurm import array_job, render_job

    monkeypatch.delenv("SKSGPU_SLURM_ACCOUNT", raising=False)
    with pytest.raises(ConfigError, match="account"):
        render_job(cfg, array_job(cfg, "S", "gpu", tmp_path))
    acct = cfg.with_overrides({"tools": {"cluster": {"account": "abc123"}}})
    text = render_job(acct, array_job(acct, "M", "gpu", tmp_path))
    assert "#SBATCH --account=abc123" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert "--shard ${SLURM_ARRAY_TASK_ID}/" in text
