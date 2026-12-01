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
    def __init__(self, rid, task, device, dataset=None):
        self.run_id, self.task, self.device, self.dataset = rid, task, device, dataset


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
    # Per shard: runs with a current result, and how many failed or are invalid.
    progress = monitor.shard_progress([specs[:2], specs[2:]], latest)
    assert progress == [{"planned": 2, "done": 2, "bad": 1}, {"planned": 3, "done": 2, "bad": 1}]


def test_slurm_not_answering_is_not_finished(monkeypatch):
    import subprocess

    monkeypatch.setattr(monitor.shutil, "which", lambda c: "/usr/bin/" + c)

    def failing(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "slurm_load_jobs error: Socket timed out")

    monkeypatch.setattr(monitor.subprocess, "run", failing)
    acct, reasons, err = monitor.slurm_jobs(["1"])
    assert acct == {} and "sacct failed (exit 1): slurm_load_jobs error" in err

    def hanging(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(monitor.subprocess, "run", hanging)
    assert "didn't answer within 30 s" in monitor.slurm_jobs(["1"])[2]
    # No rows: not finished. Final rows, still in squeue (completing): not finished.
    assert monitor.job_summary([], {}, "1") == ("not in sacct yet", True)
    done = monitor.parse_sacct("1|a|COMPLETED|00:01:00|0:0\n")["1"]
    assert monitor.job_summary(done, {}, "1") == ("1 completed", False)
    assert monitor.job_summary(done, {"1": ""}, "1")[1] is True
    # Array task states, pending ranges expanded.
    assert monitor.task_states(monitor.parse_sacct(SACCT)["39365435"]) == {
        0: "RUNNING", 1: "FAILED", 2: "PENDING", 3: "PENDING"}  # fmt: skip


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
        monitor, "slurm_jobs", lambda ids: (monitor.parse_sacct(SACCT), monitor.parse_squeue(SQUEUE), None)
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

    text, active, err = cli.status_text(cfg, "S")
    assert active and err is None and "1 running, 2 pending (Resources), 1 failed" in text
    assert f"{len(specs)} planned" in text and "Error: something broke" in text
    # Each array task's shard of the cpu plan: runs done, and what it's on now; no estimates.
    cpu = build_plan(cfg, "S", device="cpu").specs
    from sksgpu.runner import group_by_dataset, shard

    shard0 = [s.run_id for _, runs in shard(group_by_dataset(cpu), 0, 4) for s in runs]
    done0 = sum(r in shard0 for r in (specs[0].run_id, specs[1].run_id))
    assert f"sksgpu-S-cpu_0   running     {done0}/{len(shard0)} runs done" in text
    assert "sksgpu-S-cpu_2   pending" in text and "time left" not in text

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


@needs_array
def test_watch_keeps_going_until_every_job_is_finished(cfg, env_dirs, monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    from sksgpu import cli

    res = tmp_path / "results" / "S"
    (res / "jobs").mkdir(parents=True)
    monkeypatch.setattr(cli, "results_dir", lambda c, t: res)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    monitor.record_submission(res / "jobs", "smoke", [{"id": "7", "name": "sksgpu-S-cpu", "array": 2}])
    answers = iter([
        ({}, {}, "sacct didn't answer within 30 s"),  # Slurm down: keep watching
        RuntimeError("results file half-written"),  # a bad refresh: keep watching
        (monitor.parse_sacct("7_0|x|RUNNING|00:01:00|0:0\n7_1|x|PENDING|0|0:0\n"), {}, None),
        (monitor.parse_sacct("7_0|x|COMPLETED|00:09:00|0:0\n7_1|x|FAILED|0|1:0\n"), {}, None),
    ])  # fmt: skip

    def fake(ids):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a

    builds = []
    from sksgpu import planner

    orig = planner.build_plan
    monkeypatch.setattr(planner, "build_plan", lambda *a, **k: builds.append(k) or orig(*a, **k))
    monkeypatch.setattr(monitor, "slurm_jobs", fake)
    sleeps = []
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)
    args = SimpleNamespace(tier="S", jobs=None, watch=10)
    assert cli.cmd_status(cfg, args) == 0
    out = capsys.readouterr().out
    assert len(sleeps) == 3  # four refreshes; stopped once both tasks had finished
    assert "Slurm didn't answer: sacct didn't answer" in out
    assert "refresh failed at" in out and "half-written" in out
    assert "Slurm last answered" not in out.split("refresh failed")[0]
    assert len(builds) == 2  # the plans are built once per watch (all, cpu), not per refresh
    assert "1 completed, 1 failed" in (res / "status.md").read_text()

    # Ctrl-C stops a watch cleanly.
    def interrupted(ids):
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor, "slurm_jobs", interrupted)
    assert cli.cmd_status(cfg, args) == 0
    assert "stopped watching" in capsys.readouterr().out
