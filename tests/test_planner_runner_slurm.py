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


def test_shard_takes_every_nth_run():
    runs = ["r0", "r1", "r2", "r3", "r4"]
    assert shard(runs, 0, 2) == ["r0", "r2", "r4"] and shard(runs, 1, 2) == ["r1", "r3"]
    # One task per run (as `submit` sizes the arrays): task i runs run i.
    assert [shard(runs, i, len(runs)) for i in range(len(runs))] == [[r] for r in runs]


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
    # OSKAR only simulates the datasets; it isn't a predict tool.
    assert not [sp for sp in plan.specs if sp.tool == "oskar"]
    # GainCal: a second DP3 comparator, CPU only, writing an h5parm.
    gc = [sp for sp in plan.specs if sp.tool == "dp3-gaincal"]
    assert gc and {sp.device for sp in gc} == {"cpu"}
    assert all(
        "gaincal.parmdb={out}/sols.h5" in sp.argv and "gaincal.caltype=fulljones" in sp.argv for sp in gc
    )
    # DP3 runs on the CPU only, full-Jones.
    dp3 = [sp for sp in plan.specs if sp.task == "calibrate" and sp.tool == "dp3"]
    assert {sp.device for sp in dp3} == {"cpu"}
    for sp in dp3:
        assert "ddecal.mode=fulljones" in sp.argv and sp.params["solve_mode"] == "fulljones"
        assert "ddecal.usegpu=false" in sp.argv
    # hyperdrive's cpu image has no CUDA, and then no --cpu flag (clap rejects it).
    hd = [sp for sp in plan.specs if sp.tool.startswith("hyperdrive")]
    assert {sp.device for sp in hd} == {"cpu", "gpu"}
    assert not [sp for sp in hd if "--cpu" in sp.argv]
    for sp in dp3:
        assert "ddecal.datause=full" in sp.argv and sp.params["datause"] == "full"
    # Every calibrator gets the same uv-cut (in wavelengths) and solves per channel.
    cal = [sp for sp in plan.specs if sp.task == "calibrate"]
    assert {sp.params["uv_min_lambda"] for sp in cal} == {250.0}
    for sp in cal:
        argv = " ".join(sp.argv)
        if sp.tool == "dp3":
            assert "ddecal.uvlambdamin=250" in sp.argv and "ddecal.nchan=1" in sp.argv
        elif sp.tool == "dp3-gaincal":
            assert "gaincal.uvlambdamin=250" in sp.argv and "gaincal.nchan=1" in sp.argv
        else:
            assert "--uvw-min 250l" in argv and "--freq-average" not in argv
        assert sp.validate["uv_min_lambda"] == 250.0 and sp.validate["data"] == "{ms}"
    # DP3 is told where the EEP data are, rather than relying on EveryBeam's default.
    data = {"eep-grid": "{eep_grid_file}", "eep-sph": "{feko_dir}"}
    for sp in plan.specs:
        if sp.tool == "dp3" and sp.params.get("beam") in data:
            step = "ddecal" if sp.task == "calibrate" else "predict"
            assert f"{step}.coefficients_path={data[sp.params['beam']]}" in sp.argv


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


def test_containers_get_everybeam_datadir():
    from sksgpu.runner import wrap_command

    spec = RunSpec("calibrate", "dp3", "cpu", {}, ["DP3"], container="astron")
    cmd = wrap_command(spec, ["DP3"], {"containers": {"astron": "/x/astron.sif"}})
    env = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--env"]
    assert "EVERYBEAM_DATADIR=/opt/everybeam/share/everybeam" in env
    # The image sets OMP_PROC_BIND=true, which pins every thread to one CPU: always undone.
    assert "OMP_PROC_BIND=false" in env
    assert cmd[-2:] == ["/x/astron.sif", "DP3"]
    # Config env adds to these, and can't drop the OMP_PROC_BIND override by leaving it out.
    cmd = wrap_command(
        spec, ["DP3"], {"containers": {"astron": "/x/a.sif"}, "apptainer": {"env": {"X": "1"}}}
    )
    env = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--env"]
    assert {"X=1", "OMP_PROC_BIND=false"} <= set(env)


def test_run_guarded_kills_a_run_over_its_memory_limit(tmp_path):
    from sksgpu.runner import run_guarded

    hog = [sys.executable, "-c", "import time; x = bytearray(300 << 20); time.sleep(30)"]
    with open(tmp_path / "log", "w") as f:
        code, peak = run_guarded(hog, env=None, cwd=tmp_path, stdout=f, timeout=60, mem_limit=100 << 20)
    assert code == "oom" and peak > 100 << 20


def test_run_guarded_timeout_kills_the_whole_session(tmp_path):
    import time
    from pathlib import Path

    from sksgpu.runner import run_guarded

    marker = tmp_path / "grandchild.pid"
    # The grandchild would outlive a plain subprocess timeout (only the child is killed).
    cmd = ["sh", "-c", f"sleep 60 & echo $! > {marker}; wait"]
    with open(tmp_path / "log", "w") as f:
        code, _ = run_guarded(cmd, env=None, cwd=tmp_path, stdout=f, timeout=1, mem_limit=None)
    assert code == "timeout"
    pid = int(marker.read_text())
    time.sleep(0.2)
    stat = Path(f"/proc/{pid}/stat")
    alive = stat.exists() and "Z" not in stat.read_text().split(")")[1][:3]
    assert not alive


def test_out_of_memory_run_is_recorded_and_the_next_runs(tmp_path, cfg, monkeypatch):
    from sksgpu import runner

    monkeypatch.setattr(runner, "memory_limit_bytes", lambda: 100 << 20)
    ctx = RunContext(
        cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs", repeats=1, warmup=0
    )
    hog = RunSpec(
        "unit",
        "hog",
        "cpu",
        {"n": 1},
        [sys.executable, "-c", "x = bytearray(300 << 20); import time; time.sleep(30)"],
    )
    ok = RunSpec("unit", "ok", "cpu", {"n": 2}, [sys.executable, "-c", "print(1)"])
    first = execute(hog, ctx, {})
    second = execute(ok, ctx, {})
    assert first[0]["status"] == "failed" and first[0]["exit_code"] == "oom" and first[0]["peak_rss_gb"]
    assert "[sksgpu] killed" in (tmp_path / "logs" / hog.run_id / "repeat0.log").read_text()
    assert second[0]["status"] == "ok"


@needs_array
def test_unsupported_combinations_are_left_out(cfg, env_dirs):
    for tier in ("S", "M"):
        plan = build_plan(cfg, tier)
        sph = {
            sp.params["array"]
            for sp in plan.specs
            if sp.params.get("beam") == "eep-sph" and "array" in sp.params
        }
        assert sph, tier  # eep-sph still runs ...
        assert not any(cfg.variant(a).get("substations") for a in sph)  # ... but never on substations
        aterm = {sp.params.get("beam") for sp in plan.specs if sp.task == "gridding_aterm"}
        assert aterm == {"analytic"}
        assert not [sp for sp in plan.specs if sp.task == "gridding_aterm" and "-beam-model" in sp.argv]


@needs_array
def test_smoke_tier_is_small_and_quick(cfg, env_dirs):
    plan = build_plan(cfg, "S")
    assert len(plan.specs) < 60
    beam_runs = [sp for sp in plan.specs if sp.task == "beam"]
    assert beam_runs and all(sp.params["repeats"] == 1 and sp.params["n_dir"] == 50 for sp in beam_runs)
    # DP3 evaluates the beam at hyperdrive's cadence, not every timestep.
    for sp in plan.specs:
        if sp.tool == "dp3" and any(a.endswith("usebeammodel=true") for a in sp.argv):
            assert any(".beam_interval=" in a for a in sp.argv)


def test_tier_corruption_overrides(cfg):
    from sksgpu.cli import tier_corruption

    assert tier_corruption(cfg, "S")["noise_rms_jy"] == 0.0
    assert tier_corruption(cfg, "M")["noise_rms_jy"] == cfg.observation["corruption"]["noise_rms_jy"]
    assert tier_corruption(cfg, "S")["gain_amp_sigma"] == cfg.observation["corruption"]["gain_amp_sigma"]


@needs_array
def test_smoke_table_counts_only_the_latest_current_runs(cfg, env_dirs, monkeypatch, tmp_path):
    from sksgpu import cli

    monkeypatch.setattr(cli, "results_dir", lambda c, t: tmp_path)
    specs = build_plan(cfg, "S").specs
    a, b = specs[0], specs[1]
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})

    def rec(spec, status, ts):
        return {
            "run_id": spec.run_id,
            "task": spec.task,
            "tool": spec.tool,
            "device": spec.device,
            "params": spec.params,
            "status": status,
            "wall_s": 1.0,
            "timestamp": ts,
            "warmup": False,
        }

    rows = [
        rec(a, "failed", "2026-01-01T00:00:00"),  # superseded by the later ok
        rec(a, "ok", "2026-01-02T00:00:00"),
        rec(b, "ok", "2026-01-02T00:00:00"),
        {**rec(b, "failed", "2026-01-03T00:00:00"), "run_id": "not-in-the-plan"},
    ]
    (tmp_path / "results-x.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    text, bad = cli.smoke_table(cfg, "S")
    rows_text = text.split("\n\n")[0]
    assert rows_text.count(" ok ") == 2 and " failed " not in rows_text
    assert bad == len(specs) - 2  # only the runs not done count against it
    assert f"{len(specs) - 2} not run" in text


def test_results_on_older_data_are_not_done(tmp_path):
    f = tmp_path / "r.jsonl"
    recs = [
        {"run_id": "a", "status": "ok", "warmup": False, "repeat": 0, "dataset_stamp": "old"},
        {"run_id": "b", "status": "ok", "warmup": False, "repeat": 0, "dataset_stamp": "new"},
        {"run_id": "c", "status": "ok", "warmup": False, "repeat": 0},  # no dataset
        {"run_id": "d", "status": "ok", "warmup": False, "repeat": 0, "valid": False},  # wrong: run again
    ]
    f.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert done_run_ids(f, 1, {"a": "new", "b": "new"}) == {"b", "c"}
    assert done_run_ids(f, 1) == {"a", "b", "c"}


def test_gains_are_judged_only_with_the_simulation_beam(cfg, tmp_path, monkeypatch):
    import numpy as np

    from sksgpu import validate
    from sksgpu.tasks.calibrate import gains_gate

    assert gains_gate(cfg, {"beam": "analytic"}) and not gains_gate(cfg, {"beam": "eep-grid"})
    truth = np.tile(np.eye(2, dtype=complex), (1, 3, 1, 1))
    truth[0, 1] *= 1.2 * np.exp(0.3j)
    est = truth.copy()
    est[0, 1:] *= 2.0  # every station but the reference is wrong by a factor 2
    np.savez(tmp_path / "truth.npz", gains=truth)
    (tmp_path / "sols.fits").write_bytes(b"x")
    monkeypatch.setattr(validate, "read_hyperdrive_solutions", lambda p: est)
    spec = {
        "format": "hyperdrive",
        "solutions": str(tmp_path / "sols.fits"),
        "truth": str(tmp_path / "truth.npz"),
    }
    judged = validate.check_gains({**spec, "gate": True}, {})
    recorded = validate.check_gains({**spec, "gate": False}, {})
    assert judged["ok"] is False and recorded["ok"] is None
    assert recorded["amp_err_median"] == judged["amp_err_median"] > 0


def test_gain_errors_flag_conjugated_solutions():
    import numpy as np

    from sksgpu.validate import gain_errors

    rng = np.random.default_rng(3)
    n = 6
    g = np.zeros((1, n, 2, 2), dtype=complex)
    ph = np.deg2rad(30) * rng.standard_normal((n, 2))
    g[0, :, 0, 0] = (1 + 0.1 * rng.standard_normal(n)) * np.exp(1j * ph[:, 0])
    g[0, :, 1, 1] = (1 + 0.1 * rng.standard_normal(n)) * np.exp(1j * ph[:, 1])
    good = gain_errors(g.copy(), g)
    assert good["orientation"] == "direct" and good["phase_err_median_deg"] < 1e-6 and "note" not in good
    assert len(good["per_station"]) == n
    inv = gain_errors(np.linalg.inv(g), g)
    assert inv["orientation"] == "inverse" and inv["amp_err_median"] < 1e-9
    conj = gain_errors(np.conj(g), g)
    # Neither accepted orientation fits (direct: phases off; inverse: amplitudes off),
    # so it fails; conjugation fits exactly and is flagged.
    assert conj["amp_err_median"] > 0.05 or conj["phase_err_median_deg"] > 5
    assert conj["orientations"]["conjugate"] == [0.0, 0.0] and "conjugat" in conj["note"]


@needs_array
def test_dp3_beam_interval_fits_the_observation(cfg, env_dirs):
    plan = build_plan(cfg, "S")
    dur = cfg.tier("S")["reference"]["duration_s"]
    dp3 = [sp for sp in plan.specs if sp.tool == "dp3" and any("beam_interval" in a for a in sp.argv)]
    assert dp3
    for sp in dp3:
        (arg,) = [a for a in sp.argv if ".beam_interval=" in a]
        assert float(arg.split("=")[1]) == min(dur, cfg.tools["beam_cadence"]["time_interval_s"])


def test_gains_pass_or_fail_on_the_data_residual(cfg, tmp_path, monkeypatch):
    import numpy as np

    from sksgpu import validate

    truth = np.tile(np.eye(2, dtype=complex), (1, 3, 1, 1))
    est = truth.copy()
    est[0, 1:] *= np.exp(0.5j * np.array([1, -1]))[:, None]  # diagonal phases off by ~29 deg
    np.savez(tmp_path / "truth.npz", gains=truth)
    (tmp_path / "sols.fits").write_bytes(b"x")
    monkeypatch.setattr(validate, "read_hyperdrive_solutions", lambda p: est)
    spec = {
        "format": "hyperdrive",
        "solutions": str(tmp_path / "sols.fits"),
        "truth": str(tmp_path / "truth.npz"),
        "uv_min_lambda": 250.0,
        "gate": True,
    }
    seen = {}

    def fake(est, ms, truth_path, uv_min_lambda):
        seen["uv_min_lambda"] = uv_min_lambda
        return {"orientation": "direct", "uv_min_lambda": uv_min_lambda, "all": resid}

    monkeypatch.setattr(validate, "data_residual", fake)
    # The diagonal check alone fails these gains...
    assert validate.check_gains(spec, {})["ok"] is False
    # ...but with the data, a small residual on the calibrated baselines passes them,
    resid = 0.01
    good = validate.check_gains({**spec, "data": "x.ms"}, {})
    assert good["ok"] is True and "note" in good and seen["uv_min_lambda"] == 250.0
    # and a large one fails them.
    resid = 0.2
    assert validate.check_gains({**spec, "data": "x.ms"}, {})["ok"] is False


def test_time_budget_covers_the_whole_run_and_a_timeout_is_final(tmp_path, cfg):
    # Each execution takes ~0.6 s; the budget (1 s) runs out during the first repeat.
    spec = RunSpec("unit", "python", "cpu", {"n": 2}, [sys.executable, "-c", "import time; time.sleep(0.6)"])
    ctx = RunContext(
        cfg=cfg,
        results_file=tmp_path / "r.jsonl",
        log_dir=tmp_path / "logs",
        work_dir=tmp_path / "work",
        repeats=3,
        warmup=1,
        timeout_s=1.0,
    )
    recs = execute(spec, ctx, {})
    assert [r["status"] for r in recs] == ["ok", "timeout"]  # warm-up, then out of budget: stop
    assert "time budget" in (tmp_path / "logs" / spec.run_id / "repeat1.log").read_text()
    # A timeout is a result: the run isn't done again.
    assert spec.run_id in done_run_ids(ctx.results_file, 3)


@needs_array
def test_gains_are_judged_only_in_tiers_that_ask(cfg, env_dirs):
    def gates(tier):
        return {
            sp.validate["gate"]
            for sp in build_plan(cfg, tier).specs
            if sp.task == "calibrate" and sp.params.get("beam") == "analytic"
        }

    assert gates("S") == {True}  # noiseless, sky = model: judged
    assert gates("M") == {False}  # noise and a partial model: recorded, not judged


def test_slurm_time_parsing():
    from sksgpu.runner import parse_slurm_time

    assert parse_slurm_time("1-02:03:04") == 86400 + 2 * 3600 + 3 * 60 + 4
    assert parse_slurm_time("05:59:30") == 5 * 3600 + 59 * 60 + 30
    assert parse_slurm_time("12:00") == 12 * 60
    assert parse_slurm_time("45") == 45 * 60
    assert parse_slurm_time("UNLIMITED") is None and parse_slurm_time("") is None


def test_budget_never_passes_the_slurm_limit(tmp_path, cfg, monkeypatch):
    import time as _time

    from sksgpu import runner

    # The Slurm task has 1 s left beyond the margin: the run gets 1 s, not 23 h.
    monkeypatch.setattr(runner, "slurm_time_left_s", lambda: runner.SLURM_MARGIN_S + 1.0)
    spec = RunSpec("unit", "python", "cpu", {"n": 3}, [sys.executable, "-c", "import time; time.sleep(60)"])
    ctx = RunContext(cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs",
                     work_dir=tmp_path / "work", repeats=1, warmup=0)  # fmt: skip
    t0 = _time.monotonic()
    recs = execute(spec, ctx, {})
    assert recs[-1]["status"] == "timeout" and _time.monotonic() - t0 < 30


def test_done_needs_an_attempt_to_reach_its_last_repeat(tmp_path):
    f = tmp_path / "r.jsonl"

    def rec(rid, repeat, **kw):
        return {"run_id": rid, "status": "ok", "warmup": repeat < 0, "repeat": repeat, **kw}

    recs = [
        # Two attempts each killed during the last repeat's validation: 4 good repeats
        # in all, but neither attempt got through. Not done.
        rec("killed", -1), rec("killed", 0), rec("killed", 1),
        rec("killed", -1), rec("killed", 0), rec("killed", 1),
        rec("whole", -1), rec("whole", 0), rec("whole", 1), rec("whole", 2),  # done
        {"run_id": "slow", "status": "timeout", "warmup": True, "repeat": -1},  # done: a result
    ]  # fmt: skip
    f.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert done_run_ids(f, 3) == {"whole", "slow"}


def test_a_long_run_is_measured_once(tmp_path, cfg):
    slow = cfg.with_overrides({"tools": {"cluster": {"long_run_s": 0.1}}})
    spec = RunSpec("unit", "python", "cpu", {"n": 4}, [sys.executable, "-c", "import time; time.sleep(0.3)"])
    ctx = RunContext(cfg=slow, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs",
                     work_dir=tmp_path / "work", repeats=3, warmup=1)  # fmt: skip
    recs = execute(spec, ctx, {})
    assert len(recs) == 1 and recs[0]["measured_once"] and not recs[0]["warmup"] and recs[0]["repeat"] == 2
    assert spec.run_id in done_run_ids(ctx.results_file, 3)


@needs_array
def test_clean_and_tier_l_aterm_sweeps(cfg, env_dirs):
    m = build_plan(cfg, "M").specs
    clean = [sp for sp in m if sp.task == "clean"]
    # Every gridder, CPU and GPU, with the same fixed number of major cycles.
    assert {(sp.tool, sp.device, sp.variant) for sp in clean} == {
        ("wsclean-wgridder", "cpu", "release"),
        ("wsclean-idg", "cpu", "release"),
        ("wsclean-idg", "gpu", "release"),
        ("wsclean-idg-hybrid", "gpu", "release"),
        # The host control: the CPU gridders again, in the GPU array, without the GPU.
        ("wsclean-wgridder", "gpu", "gpu-node"),
        ("wsclean-idg", "gpu", "gpu-node"),
    }
    for sp in clean:
        a = " ".join(sp.argv)
        assert "-nmiter 5" in a and "-niter 10000" in a and sp.params["major_cycles"] == 5
        # Every GPU-node run gets the GPU flag (its image's WSClean needs the CUDA driver);
        # the host control selects a CPU gridder.
        assert sp.use_gpu == (sp.device == "gpu")
        assert ("-idg-mode gpu" in a or "-idg-mode hybrid" in a) == (
            sp.device == "gpu" and sp.variant == "release"
        )
        # Sub-image deconvolution only above 1024 pixels, and recorded where it applies.
        big_image = sp.params["image_size"] > 1024
        assert ("-parallel-deconvolution 1024" in a) == big_image
        assert sp.params.get("parallel_deconvolution") == (1024 if big_image else None)
    assert len({sp.run_id for sp in clean}) == len(clean)
    assert "[gpu-node]" in next(sp for sp in clean if sp.variant == "gpu-node").label()
    assert {sp.params["image_size"] for sp in clean} >= {1024, 4096}
    # Tier L: a-term imaging up to 32k and across the arrays; clean up to 16k.
    big = build_plan(cfg, "L").specs
    aterm = [sp for sp in big if sp.task == "gridding_aterm"]
    assert max(sp.params["image_size"] for sp in aterm) == 32768
    assert len({sp.params["array"] for sp in aterm}) == 4 and {sp.device for sp in aterm} == {"cpu", "gpu"}
    assert max(sp.params["image_size"] for sp in big if sp.task == "clean") == 16384


def test_a_run_too_big_for_local_disk_spills(tmp_path):
    from sksgpu.storage import Stager

    archive, fast, spill = tmp_path / "archive", tmp_path / "local", tmp_path / "spill"
    ms = archive / "datasets" / "d.ms"
    ms.mkdir(parents=True)
    (ms / "table.f0").write_bytes(b"x" * 1_000_000)  # 1 MB
    cfg = {"archive": str(archive), "fast": str(fast), "spill": str(spill), "fast_quota_gb": 0.0025,
           "fast_min_free_gb": 0}  # fmt: skip
    st = Stager(cfg)
    # Fits locally (2 MB of a 2.5 MB quota).
    assert st.stage("d", factor=2.0) == fast / "staged" / "d.ms" and st.where["d"][0] == "local"
    st.unstage("d")
    assert not (fast / "staged" / "d.ms").exists()
    # Needs 3 MB: a private copy on the spill directory, removed with its directory after.
    path = st.stage("d", factor=3.0)
    assert st.where["d"][0] == "scratch" and path.parent.parent == spill and path.exists()
    st.unstage("d")
    assert not path.parent.exists()
    # Fits the quota, but the local disk is full of other jobs' files: spills anyway,
    # recorded as a fallback (so the run can be repeated on local disk).
    (fast / "staged" / "other").write_bytes(b"x" * 2_000_000)
    path = st.stage("d", factor=1.0)
    assert st.where["d"][0] == "scratch-fallback" and path.parent.parent == spill
    st.unstage("d")
    assert not path.parent.exists()
    # No spill directory set (or its variables unset): too big is an error, as before.
    import pytest

    from sksgpu.storage import StorageError

    with pytest.raises(StorageError):
        Stager({**cfg, "spill": "${UNSET_VAR_XYZ}/spill"}).stage("d", factor=3.0)


@needs_array
def test_wsclean_runs_are_sized_and_keep_temporary_files_with_the_data(cfg, env_dirs):
    specs = [sp for sp in build_plan(cfg, "M").specs if sp.argv and sp.argv[0] == "wsclean"]
    factor = {"gridding": 2.0, "gridding_aterm": 2.0, "degridding": 3.0, "clean": 3.0}
    for sp in specs:
        assert sp.stage_factor == factor[sp.task], sp.task
        assert "-temp-dir {temp_dir}" in " ".join(sp.argv)
    # Predicts write a full copy of the data next to it.
    for sp in build_plan(cfg, "M").specs:
        if sp.task in ("predict", "model"):
            assert sp.stage_factor == 2.0, sp.label()


def test_temp_dir_falls_back_to_the_runs_own_dir(tmp_path, cfg):
    spec = RunSpec("unit", "python", "cpu", {"n": 5}, [sys.executable, "-c", "print('{temp_dir}')"])
    ctx = RunContext(cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs",
                     work_dir=tmp_path / "work", repeats=1, warmup=0)  # fmt: skip
    execute(spec, ctx, {"temp_dir": ""})
    assert (
        str(tmp_path / "work" / spec.run_id) in (tmp_path / "logs" / spec.run_id / "repeat0.log").read_text()
    )
