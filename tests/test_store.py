"""The results database: storing records, deciding run states, Slurm verdicts, marks."""

from __future__ import annotations

import json

from sksgpu import store


def _rec(rid, attempt, repeat, status="ok", warmup=None, ts="2026-12-01T00:00:0", **kw):
    warm = (repeat < 0) if warmup is None else warmup
    return {"run_id": rid, "attempt": attempt, "repeat": repeat, "warmup": warm, "status": status,
            "timestamp": f"{ts}{max(repeat, 0)}", **kw}  # fmt: skip


def _attempts(*recs):
    out: dict = {}
    for r in recs:
        out.setdefault(r["attempt"], []).append(r)
    return out


def test_decide_one_case_per_rule():
    done = _attempts(_rec("r", "1", -1), _rec("r", "1", 0), _rec("r", "1", 1), _rec("r", "1", 2))
    assert store.decide(done, 3)[:2] == (store.DONE, "")
    timeout = _attempts(_rec("r", "1", -1, status="timeout", wall_s=7200.0))
    assert store.decide(timeout, 3)[:2] == (store.FINAL, "timed out after 2.0 h")
    failed = _attempts(_rec("r", "1", -1, status="failed", exit_code=1, error_tail="foo\nError: boom\n"))
    assert store.decide(failed, 3)[:2] == (store.RERUN, "failed: Error: boom")
    invalid = _attempts(_rec("r", "1", 0, valid=False, validation={"amp_err_median": 0.2}))
    assert store.decide(invalid, 1)[:2] == (store.RERUN, "invalid: amp err 0.2")
    old = _attempts(_rec("r", "1", 0, dataset_stamp="v1"))
    assert store.decide(old, 1, stamp="v2")[:2] == (
        store.RERUN,
        "measured on an older version of its dataset",
    )
    assert store.decide({}, 3)[:2] == (store.TO_RUN, "")


def test_attempts_that_stop_short_are_not_done_however_many_repeats_they_add_up_to():
    # Two attempts, each killed by Slurm after repeat 1: 4 good repeats, never done.
    recs = _attempts(
        _rec("r", "100", -1), _rec("r", "100", 0), _rec("r", "100", 1),
        _rec("r", "200", -1, ts="2026-12-02T00:00:0"), _rec("r", "200", 0, ts="2026-12-02T00:00:0"),
        _rec("r", "200", 1, ts="2026-12-02T00:00:0"),
    )  # fmt: skip
    assert store.decide(recs, 3, slurm={"200": "OUT_OF_MEMORY"})[:2] == (
        store.RERUN,
        "killed by Slurm: OUT_OF_MEMORY after repeat 1",
    )
    assert store.decide(recs, 3, slurm={"200": "RUNNING"})[0] == store.RUNNING
    assert store.decide(recs, 3)[1] == "ended early after repeat 1 (no Slurm record)"
    # Killed before anything finished: only the attempt's "started" row.
    started = _attempts({"run_id": "r", "attempt": "300", "status": store.STARTED, "timestamp": "t"})
    assert store.decide(started, 3, slurm={"300": "TIMEOUT"})[1] == (
        "killed by Slurm: TIMEOUT before any execution finished"
    )


def test_marks_override():
    done = _attempts(_rec("r", "1", 0))
    assert store.decide(done, 1, mark_={"action": "skip", "reason": "too slow"})[:2] == (
        store.SKIPPED,
        "skipped: too slow",
    )
    # Re-run until an attempt after the mark is done.
    mark = {"action": "rerun", "reason": "new build", "time": "2026-12-01T12"}
    assert store.decide(done, 1, mark_=mark)[:2] == (store.RERUN, "marked for re-run: new build")
    later = _attempts(_rec("r", "1", 0), _rec("r", "2", 0, ts="2026-12-02T00:00:0"))
    assert store.decide(later, 1, mark_=mark)[0] == store.DONE


def test_store_add_import_states_and_slurm(tmp_path):
    db = store.connect(path=tmp_path / "db.sqlite")
    r0 = _rec("a", "11", 0, host={"slurm_job_id": "11"})
    assert store.add(db, [r0], "M") == 1 and store.add(db, [r0], "M") == 0  # each record once
    # The backup files: lines the database lacks are loaded; broken lines skipped.
    res = tmp_path / "M"
    res.mkdir()
    r1 = _rec("b", "12", -1)
    (res / "results-gpu-b.jsonl").write_text(json.dumps(r0) + "\n" + json.dumps(r1) + "\n{cut sho")
    assert store.import_files(db, res, "M") == 1
    store.started(db, "M", "c", "13")

    class Spec:
        def __init__(self, rid):
            self.run_id = rid

    # Slurm's verdict on attempts that stopped short, asked once they're final.
    asked = []

    def ask(ids, since):
        asked.append((tuple(ids), since))
        return {"11": "COMPLETED", "12": "OUT_OF_MEMORY", "13": "RUNNING"}

    assert store.update_slurm(db, "M", ask) == 3
    st = store.states(db, "M", [Spec("a"), Spec("b"), Spec("c"), Spec("d")], repeats=1)
    assert st["a"]["state"] == store.DONE and st["a"]["records"][0]["run_id"] == "a"
    assert (st["b"]["state"], st["b"]["reason"]) == (
        store.RERUN,
        "killed by Slurm: OUT_OF_MEMORY after the warm-up",
    )
    assert st["c"]["state"] == store.RUNNING and st["d"]["state"] == store.TO_RUN
    # "started" rows aren't results.
    assert {r["run_id"] for r in store.records(db, "M")} == {"a", "b"}
    # Next time, only the live one is asked about again (COMPLETED, OUT_OF_MEMORY are final).
    store.update_slurm(db, "M", ask)
    assert set(asked[-1][0]) == {"13"}
    # Marks: skip, then clear.
    store.mark(db, "M", ["a"], "skip", "not needed")
    assert store.states(db, "M", [Spec("a")], 1)["a"]["state"] == store.SKIPPED
    store.mark(db, "M", ["a"], "clear", "")
    assert store.states(db, "M", [Spec("a")], 1)["a"]["state"] == store.DONE


def test_the_runner_stores_each_record_as_it_goes(tmp_path, cfg):
    import sys

    from sksgpu.runner import RunContext, RunSpec, execute

    db = store.connect(path=tmp_path / "db.sqlite")
    spec = RunSpec("unit", "python", "cpu", {"n": 9}, [sys.executable, "-c", "print(1)"])
    ctx = RunContext(cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs",
                     work_dir=tmp_path / "work", repeats=2, warmup=1)  # fmt: skip
    recs = execute(
        spec, ctx, {}, meta={"tier": "M", "attempt": "77"}, on_record=lambda r: store.add(db, [r], "M")
    )
    stored = store.records(db, "M")
    assert len(stored) == len(recs) == 3 and {r["attempt"] for r in stored} == {"77"}
    # And the backup file has the same records.
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 3


def test_a_timeout_is_a_result_only_at_the_current_limit():
    # Cut short at ~5.8 h by a task queued with 6 h, now that runs get 23 h: run again.
    short = _attempts(_rec("r", "1", -1, status="timeout", wall_s=5.8 * 3600, budget_s=5.8 * 3600))
    assert store.decide(short, 3, limit_s=23 * 3600)[:2] == (
        store.RERUN,
        "timed out at 5.8 h, under the current limit (23 h)",
    )
    # Old records have no budget: the time spent stands in for it.
    old = _attempts(_rec("r", "1", -1, status="timeout", wall_s=5.8 * 3600))
    assert store.decide(old, 3, limit_s=23 * 3600)[0] == store.RERUN
    # Used (close to) the whole limit: final.
    full = _attempts(_rec("r", "1", -1, status="timeout", wall_s=22.9 * 3600, budget_s=23 * 3600))
    assert store.decide(full, 3, limit_s=23 * 3600)[:2] == (store.FINAL, "timed out after 22.9 h")


def test_runs_state_filter_takes_hyphens_or_spaces(cfg, monkeypatch, capsys):
    from types import SimpleNamespace

    from sksgpu import cli

    class Spec:
        def __init__(self, rid):
            self.run_id = rid

        def label(self):
            return f"task/{self.run_id}"

    specs = [Spec("a"), Spec("b"), Spec("c")]
    monkeypatch.setattr("sksgpu.planner.build_plan", lambda *a, **k: SimpleNamespace(specs=specs))
    st = {
        "a": {"state": store.RERUN, "reason": "x"},
        "b": {"state": store.TO_RUN, "reason": ""},
        "c": {"state": store.DONE, "reason": ""},
    }
    monkeypatch.setattr(cli, "run_states", lambda *a, **k: st)
    for want, shown in (("needs-re-run", "a"), ("needs re-run", "a"), ("to-run", "b"), ("done", "c")):
        cli.cmd_runs(cfg, SimpleNamespace(tier="M", device=None, state=want))
        out = capsys.readouterr().out
        assert f"task/{shown}" in out and "1 shown" in out, want


def test_reparse_fills_stage_times_from_kept_logs_only_if_the_log_is_the_records(tmp_path):
    import os
    from datetime import datetime, timezone

    from sksgpu.parsers import parse

    db = store.connect(path=tmp_path / "db.sqlite")
    now = datetime.now(timezone.utc)
    logs = {}
    for rid in ("aaa", "bbb", "ccc"):
        logs[rid] = tmp_path / rid / "repeat1.log"
        logs[rid].parent.mkdir()
        logs[rid].write_text(
            "Job timings of the whole run (wall time 10.0 s):\n"
            "  job type  jobs  wall (s)\n"
            "  invert  2  4.0  4.0  2.0\n"
        )
    old = now.timestamp() - 86400
    os.utime(logs["bbb"], (old, old))  # bbb's record is a day older than its log: a later attempt wrote it
    recs = [_rec(rid, "1", 0, log=str(logs[rid]), internal={}) for rid in ("aaa", "bbb")]
    recs.append(_rec("ccc", "1", 0, log=str(tmp_path / "gone.log")))
    for r in recs:
        r["timestamp"] = now.isoformat()  # when the run ended: its log was last written then
    store.add(db, recs, "M")
    parser_of = {"aaa": "wsclean", "bbb": "wsclean", "ccc": "wsclean"}

    assert store.reparse(db, "M", parser_of, parse) == (1, 2)
    got = {r["run_id"]: r.get("internal") for r in store.records(db, "M")}
    assert got["aaa"] == {"total_s": 10.0, "invert_s": 4.0, "invert_jobs": 2}
    assert got["bbb"] == {}
    assert store.reparse(db, "M", parser_of, parse) == (0, 2)  # nothing new the second time
    assert store.import_files(db, tmp_path, "M") == 0
    assert len(store.records(db, "M")) == 3


def test_mark_every_run_in_a_container_for_rerun(cfg, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from sksgpu import cli
    from sksgpu.planner import build_plan

    db = store.connect(path=tmp_path / "db.sqlite")
    monkeypatch.setattr(store, "connect", lambda *a, **k: db)
    specs = build_plan(cfg, "S").specs
    astron = {s.run_id for s in specs if s.container == "astron"}
    assert astron and astron != {s.run_id for s in specs}
    args = SimpleNamespace(tier="S", run_ids=[], container="astron", rerun=True, skip=False, clear=False,
                           reason="pinned to one CPU")  # fmt: skip
    assert cli.cmd_mark(cfg, args) == 0
    assert f"marked {len(astron)} runs: rerun" in capsys.readouterr().out
    marked = {r for (r,) in db.execute("select run_id from marks where action = 'rerun'")}
    assert marked == astron
    assert cli.cmd_mark(cfg, SimpleNamespace(**{**vars(args), "container": None})) == 1  # nothing named
