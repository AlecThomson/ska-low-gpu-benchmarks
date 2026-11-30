from __future__ import annotations

import json
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

from sksgpu import monitor

from .conftest import needs_array

SACCT = """\
39365434|sksgpu-sim-S|COMPLETED|00:02:15|0:0
39365435_[2-3]|sksgpu-S-cpu|PENDING|00:00:00|0:0
39365435_0|sksgpu-S-cpu|RUNNING|00:01:00|0:0
39365435_1|sksgpu-S-cpu|FAILED|00:15:07|1:0
39365436_0|sksgpu-S-gpu|COMPLETED|00:08:14|0:0
39365437|sksgpu-summary-S|PENDING|00:00:00|0:0
39365438|other|CANCELLED by 123|00:00:00|0:0
"""
SQUEUE = """\
39365435_[2-3]|PENDING|Resources
39365435_0|RUNNING|None
39365437|PENDING|Dependency
"""


def test_sacct_and_squeue_are_summarised_per_job():
    acct, reasons = monitor.parse_sacct(SACCT), monitor.parse_squeue(SQUEUE)
    cpu, active = monitor.job_summary(acct["39365435"], reasons, "39365435")
    assert cpu == "1 running, 2 pending (Resources), 1 failed" and active
    sim, active = monitor.job_summary(acct["39365434"], reasons, "39365434")
    assert sim == "1 completed" and not active
    summary, _ = monitor.job_summary(acct["39365437"], reasons, "39365437")
    assert summary == "1 pending (Dependency)"
    assert acct["39365438"][0]["state"] == "CANCELLED"
    assert monitor._range_count("[0-7%4]") == 8 and monitor._range_count("[1,3-4]") == 3


def test_now_running_reads_the_last_starting_line(tmp_path):
    t0 = (datetime.now() - timedelta(minutes=3)).strftime("%Y-%m-%d %H:%M:%S")
    (tmp_path / "sksgpu-S-cpu-39365435_0.out").write_text(
        "node: c024\n"
        "2026-11-30 21:41:15,217 INFO sksgpu.runner: aaa repeat 0 starting calibrate/dp3/cpu array=smoke\n"
        "2026-11-30 21:41:18,000 INFO sksgpu.runner: aaa repeat 0 calibrate/dp3/cpu array=smoke: 2.4 s (ok)\n"
        f"{t0},100 INFO sksgpu.runner: bbb warmup starting beam/ska_benchmark/cpu \n"
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},100 INFO sksgpu.runner: bbb repeat 0 starting "
        "beam/ska_benchmark/cpu \n"
    )
    # Timed from the run's first execution (its warm-up), not its latest repeat.
    what, age, rid = monitor.now_running(tmp_path, "39365435", "0")
    assert what == "beam/ska_benchmark/cpu" and rid == "bbb" and 170 < age < 300
    assert monitor.now_running(tmp_path, "39365435", "1") is None


def test_clean_log_drops_time_block_and_apptainer_info():
    text = (
        "INFO:    fuse2fs not found\n"
        "std exception detected: File not found\n"
        "Command exited with non-zero status 1\n"
        '\tCommand being timed: "apptainer exec ..."\n'
        "\tMaximum resident set size (kbytes): 55120\n"
        "\tExit status: 1\n"
    )
    assert monitor.clean_log(text) == [
        "std exception detected: File not found",
        "Command exited with non-zero status 1",
    ]


class _Spec:
    def __init__(self, rid, task, device, dataset=None, tool=None, params=None):
        self.run_id, self.task, self.device, self.dataset, self.tool = rid, task, device, dataset, tool
        self.params = params or {}


def test_tally_counts_only_current_results_and_estimates_time_left():
    specs = [_Spec(f"r{i}", "calibrate", "cpu", "ds") for i in range(4)] + [_Spec("k", "kernel", "gpu")]
    recs = [
        {"run_id": "r0", "status": "ok", "valid": True, "task": "calibrate", "device": "cpu",
         "wall_s": 10, "dataset_stamp": "new", "timestamp": "2"},
        {"run_id": "r1", "status": "ok", "valid": False, "task": "calibrate", "device": "cpu",
         "wall_s": 30, "dataset_stamp": "new", "timestamp": "2"},
        {"run_id": "r2", "status": "failed", "task": "calibrate", "device": "cpu",
         "wall_s": 1, "dataset_stamp": "new", "timestamp": "2"},
        {"run_id": "r3", "status": "ok", "valid": True, "task": "calibrate", "device": "cpu",
         "wall_s": 5, "dataset_stamp": "old", "timestamp": "1"},  # older data: doesn't count
        {"run_id": "k", "status": "ok", "valid": None, "task": "kernel", "device": "gpu",
         "wall_s": 3, "timestamp": "2"},
    ]  # fmt: skip
    stamps = {f"r{i}": "new" for i in range(4)}
    latest = monitor.latest_results(specs, stamps, recs)
    counts = monitor.tally(specs, latest)
    assert dict(counts[("calibrate", "cpu")]) == {"valid": 1, "invalid": 1, "failed": 1, "to run": 1}
    assert dict(counts[("kernel", "gpu")]) == {"ran": 1}
    # Left: r3 (no current result), r1 (invalid) and r2 (failed) run again. r1 has its own
    # 30 s; r2 and r3 take calibrate/cpu's median(10, 30) = 20 s. Over 2 workers.
    assert [s.run_id for s in monitor.runs_left(specs, latest)] == ["r1", "r2", "r3"]
    assert monitor.time_left_s(specs, latest, workers=2) == ((30 + 20 + 20) / 2, 0, 0)
    # Each run is all its executions (warm-ups + repeats).
    assert monitor.time_left_s(specs, latest, workers=2, executions=4) == (4 * 70 / 2, 0, 0)
    # A task and device with no passed run yet isn't guessed from other tasks: it's counted
    # apart. Records of tasks not planned (the simulation's) don't count.
    specs.append(_Spec("new", "beam", "cpu"))
    sim = [{"run_id": "s", "status": "ok", "task": "simulate", "tool": "oskar", "device": "gpu",
            "wall_s": 3000, "timestamp": "0"}]  # fmt: skip
    assert monitor.time_left_s(specs, latest, workers=1, history=sim) == (70, 0, 1)
    assert monitor.time_left_s([_Spec("x", "kernel", "cpu")], {}, workers=1, history=sim) is None


def test_time_left_uses_the_most_alike_earlier_runs_and_time_spent():
    def rec(rid, tool, beam, n_src, wall):
        return {"run_id": rid, "status": "ok", "task": "calibrate", "tool": tool, "device": "gpu",
                "params": {"beam": beam, "n_src": n_src}, "wall_s": wall, "timestamp": "0"}  # fmt: skip

    # Earlier runs (new run ids since, after a settings change): eep-sph is slow, and
    # more sources are slower.
    old = [
        rec("o1", "hyperdrive", "analytic", 10, 2.0),
        rec("o2", "hyperdrive", "eep-sph", 10, 200.0),
        rec("o3", "hyperdrive", "analytic", 1000, 50.0),
    ]

    def spec(rid, tool, beam, n_src):
        return _Spec(rid, "calibrate", "gpu", tool=tool, params={"beam": beam, "n_src": n_src})

    # Same beam and sources; same beam, other sources (median of that beam's runs);
    # a tool never run: calibrate/gpu's median (median(2, 200, 50) = 50).
    left = [spec("a", "hyperdrive", "eep-sph", 10), spec("b", "hyperdrive", "analytic", 100),
            spec("c", "dp3", "none", 10)]  # fmt: skip
    assert monitor.time_left_s(left, {}, workers=1, history=old) == (200 + 26 + 50, 0, 0)
    # Nothing to go on: no estimate.
    assert monitor.time_left_s(left, {}, workers=1) is None
    # Time already spent comes off; a run past its estimate counts as such, adding nothing.
    est = monitor.time_left_s(left, {}, workers=1, history=old, running={"a": 150.0, "b": 100.0})
    assert est == (50 + 0 + 50, 1, 0)


def test_submission_record_roundtrip(tmp_path):
    monitor.record_submission(tmp_path, "smoke", [{"id": "1", "name": "a"}], "abc")
    monitor.record_submission(tmp_path, "smoke", [{"id": "2", "name": "b"}], "abd")
    assert monitor.last_submission(tmp_path)["jobs"][0]["id"] == "2"
    assert monitor.last_submission(tmp_path / "nowhere") is None


@needs_array
def test_status_logs_and_collect(cfg, env_dirs, monkeypatch, tmp_path, capsys):
    from sksgpu import cli
    from sksgpu.planner import build_plan

    res = tmp_path / "results" / "S"
    (res / "jobs").mkdir(parents=True)
    repo = tmp_path / "repo"
    monkeypatch.setattr(cli, "results_dir", lambda c, t: res)
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    monkeypatch.setattr(
        monitor, "slurm_jobs", lambda ids: (monitor.parse_sacct(SACCT), monitor.parse_squeue(SQUEUE))
    )
    specs = build_plan(cfg, "S").specs
    log = res / "logs" / specs[1].run_id / "repeat0.log"
    log.parent.mkdir(parents=True)
    log.write_text("INFO:    noise\nError: something broke\n\tExit status: 1\n")
    (log.parent / "beam.json").write_text("{}")
    (res / "big.ms").mkdir()  # datasets never go in the bundle
    recs = [
        {"run_id": specs[0].run_id, "task": specs[0].task, "tool": specs[0].tool, "device": specs[0].device,
         "params": specs[0].params, "status": "ok", "valid": True, "wall_s": 2.0, "timestamp": "2026"},
        {"run_id": specs[1].run_id, "task": specs[1].task, "tool": specs[1].tool, "device": specs[1].device,
         "params": specs[1].params, "status": "failed", "exit_code": 1, "wall_s": 1.0, "timestamp": "2026",
         "log": str(log), "error_tail": "Error: something broke"},
    ]  # fmt: skip
    (res / "results-cpu-0of4.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    monitor.record_submission(res / "jobs", "smoke", [{"id": "39365435", "name": "sksgpu-S-cpu", "array": 4}])

    text, active = cli.status_text(cfg, "S")
    assert active and "1 running, 2 pending (Resources), 1 failed" in text
    assert f"{len(specs)} planned" in text and "Error: something broke" in text

    assert cli.main(["logs", "--tier", "S"]) == 0
    out = capsys.readouterr().out
    assert (
        specs[1].run_id in out
        and "something broke" in out
        and "noise" not in out
        and "Exit status" not in out
    )

    assert cli.main(["collect", "--tier", "S", "--bundle"]) == 0
    dst = repo / "results" / "S"
    assert (dst / "results-cpu-0of4.jsonl").exists() and (dst / "status.md").exists()
    assert "something broke" in (dst / "failed_runs.txt").read_text()
    assert (dst / "runs" / specs[1].run_id / "beam.json").exists()
    (tar,) = (repo / "results").glob("S-*.tar.gz")
    with tarfile.open(tar) as t:
        names = t.getnames()
    assert "S/results-cpu-0of4.jsonl" in names and not any(".ms" in n for n in names)


def test_smoke_jobs_are_short(cfg, tmp_path, monkeypatch):
    from sksgpu.cli import main

    env = tmp_path / "t.env"
    env.write_text(f"SKSGPU_SLURM_ACCOUNT=abc\nSKSGPU_DATA={tmp_path}/data\nSKSGPU_SLURM_QOS_SMALL=express\n")
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_DATA", "SKSGPU_SLURM_QOS_SMALL"):
        monkeypatch.delenv(k, raising=False)
    assert main(["--env-file", str(env), "submit", "--step", "smoke", "--dry-run"]) == 0
    jobs = Path(tmp_path) / "data" / "sksgpu" / "results" / "S" / "jobs"
    for name in ("sksgpu-sim-S", "sksgpu-S-cpu", "sksgpu-S-gpu"):
        assert "#SBATCH --time=00:45:00" in (jobs / f"{name}.sbatch").read_text(), name
    assert "#SBATCH --time=00:15:00" in (jobs / "sksgpu-smoke-summary.sbatch").read_text()


def test_failed_and_invalid_show_as_rerun_while_active():
    specs = [_Spec("a", "calibrate", "cpu"), _Spec("b", "calibrate", "cpu"), _Spec("c", "calibrate", "cpu")]
    latest = {
        "a": {"run_id": "a", "status": "ok", "valid": False},
        "b": {"run_id": "b", "status": "failed"},
        "c": {"run_id": "c", "status": "ok", "valid": True},
    }
    assert dict(monitor.tally(specs, latest)[("calibrate", "cpu")]) == {"invalid": 1, "failed": 1, "valid": 1}
    assert dict(monitor.tally(specs, latest, rerun=True)[("calibrate", "cpu")]) == {"re-run": 2, "valid": 1}
