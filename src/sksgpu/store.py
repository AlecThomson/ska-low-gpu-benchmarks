"""The results database: one SQLite file (``storage.ledger``) every task writes to.

Each benchmark task writes each execution (warm-up or repeat) straight into it,
waiting its turn on the file lock (tested safe on the cluster's NFS). The
per-task JSON Lines files are still written alongside as a backup;
``import_files`` loads any line the database is missing (e.g. a write that
failed, or results from before the database), so nothing depends on them.

Tables:

* ``executions``: every record, whole (``record`` JSON) plus the columns used
  to decide (run, attempt, repeat, warm-up, status, verdict, dataset version).
* ``slurm``: how Slurm ended an attempt that stopped short (OUT_OF_MEMORY,
  TIMEOUT, CANCELLED...), from ``sacct``.
* ``marks``: manual decisions (re-run or skip a run, with a reason).

``decide`` turns a run's attempts into one state and reason; ``states`` does it
for a tier's plan. Everything (submit, status, runs, logs, report) reads them.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

TIMEOUT_S = 300  # how long a writer waits for the lock before giving up

SCHEMA = """
create table if not exists executions (
    hash text primary key,          -- of the record: the same record is stored once
    tier text, run_id text, attempt text,
    repeat integer, warmup integer, status text, valid integer,
    dataset_stamp text, timestamp text,
    record text                     -- the whole record, JSON
);
create index if not exists executions_run on executions (tier, run_id);
create table if not exists slurm (
    attempt text primary key,       -- the Slurm task's own job id
    state text, checked text
);
create table if not exists marks (
    tier text, run_id text, action text, reason text, user text, time text
);
"""

# Run states. "running" is an attempt Slurm still has; "final" a timeout (a result).
TO_RUN, DONE, FINAL, RERUN, RUNNING, SKIPPED = "to run", "done", "final", "needs re-run", "running", "skipped"
STARTED = "started"  # the status of an attempt's first row, written before anything runs
QUEUED = "queued"  # to run, but already waiting (or starting) in an earlier array
SLURM_LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------
def ledger_path(cfg) -> Path:
    """``storage.ledger``, or sksgpu.sqlite next to the tiers' results directories."""
    from .config import unexpanded_vars

    p = (cfg.storage or {}).get("ledger")
    if p and not unexpanded_vars(p):
        return Path(p)
    from .cli import results_dir

    return results_dir(cfg, "_").parent / "sksgpu.sqlite"


def connect(cfg=None, path: Path | None = None) -> sqlite3.Connection:
    """The database, created if needed. Rollback journal (not WAL, which needs shared
    memory that NFS doesn't give); writers wait up to TIMEOUT_S for the lock."""
    path = Path(path or ledger_path(cfg))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=TIMEOUT_S)
    db.executescript(SCHEMA)
    return db


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def attempt_of(rec: dict) -> str:
    """The attempt a record belongs to: the Slurm task's own job id (one task, one
    attempt), or the record's own attempt id outside Slurm."""
    if rec.get("attempt"):
        return str(rec["attempt"])
    host = rec.get("host") or {}
    if host.get("slurm_job_id"):
        return str(host["slurm_job_id"])
    return f"local-{host.get('hostname', '?')}"


def _row(rec: dict, tier: str) -> tuple:
    text = json.dumps(rec, sort_keys=True, default=str)
    valid = rec.get("valid")
    return (
        hashlib.sha1(text.encode()).hexdigest(),
        rec.get("tier") or tier,
        rec.get("run_id"),
        attempt_of(rec),
        int(rec["repeat"]) if rec.get("repeat") is not None else None,
        int(bool(rec.get("warmup"))),
        rec.get("status"),
        None if valid is None else int(bool(valid)),
        rec.get("dataset_stamp"),
        rec.get("timestamp"),
        text,
    )


def add(db: sqlite3.Connection, recs: list[dict], tier: str) -> int:
    """Store records (each once); returns how many were new."""
    rows = [_row(r, tier) for r in recs if r.get("run_id")]
    with db:
        before = db.total_changes
        db.executemany("insert or ignore into executions values (?,?,?,?,?,?,?,?,?,?,?)", rows)
        return db.total_changes - before


def import_files(db: sqlite3.Connection, results_dir: Path, tier: str) -> int:
    """Load the per-task backup files' lines that the database doesn't have yet."""
    recs = []
    for f in sorted(Path(results_dir).glob("results-*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # a line cut short by a killed task
            if isinstance(rec, dict):
                recs.append(rec)
    return add(db, recs, tier) if recs else 0


def reparse(db: sqlite3.Connection, tier: str, parser_of: dict[str, str], parse) -> tuple[int, int]:
    """Read stage times again from the kept logs of a tier's stored records (after a
    parser fix), into the records' ``internal``. A log is used only if it was last
    written when its record was made: a later attempt of the run rewrites the same file.
    Returns (records updated, records whose log was missing or rewritten)."""
    rows = db.execute(
        "select hash, record from executions where tier = ? and status is not ?", (tier, STARTED)
    ).fetchall()
    updated = stale = 0
    with db:
        for h, text in rows:
            rec = json.loads(text)
            name = parser_of.get(rec.get("run_id"), "none")
            if name == "none" or not rec.get("log"):
                continue
            log_file = Path(rec["log"])
            try:
                made = datetime.fromisoformat(rec["timestamp"]).timestamp()
                fresh = abs(log_file.stat().st_mtime - made) < 600
            except (OSError, KeyError, TypeError, ValueError):
                fresh = False
            if not fresh:
                stale += 1
                continue
            internal = parse(name, log_file.read_text(errors="replace"))
            if internal and internal != rec.get("internal"):
                rec["internal"] = internal
                # the hash stays: it is the original record's, so importing that again is still a no-op
                db.execute(
                    "update executions set record = ? where hash = ?",
                    (json.dumps(rec, sort_keys=True, default=str), h),
                )
                updated += 1
    return updated, stale


def started(db: sqlite3.Connection, tier: str, run_id: str, attempt: str, **info) -> None:
    """Note that an attempt began, before anything runs: an attempt Slurm kills before
    its first execution is recorded still shows up, with Slurm's reason."""
    now = datetime.now(timezone.utc).isoformat()
    add(
        db,
        [{"run_id": run_id, "tier": tier, "attempt": attempt, "status": STARTED, "timestamp": now, **info}],
        tier,
    )


def mark(db: sqlite3.Connection, tier: str, run_ids: list[str], action: str, reason: str) -> None:
    if action not in ("rerun", "skip", "clear"):
        raise ValueError(f"unknown mark {action!r}")
    now = datetime.now(timezone.utc).isoformat()
    with db:
        db.executemany(
            "insert into marks values (?,?,?,?,?,?)",
            [(tier, r, action, reason, getpass.getuser(), now) for r in run_ids],
        )


def update_slurm(db: sqlite3.Connection, tier: str, ask=None) -> int:
    """Ask Slurm how the attempts that stopped short ended (``ask``: job ids -> {id:
    state}, default ``monitor.slurm_states``). Final states are kept; live ones are
    asked again next time. Returns how many changed."""
    from .monitor import slurm_states

    ask = ask or slurm_states
    rows = db.execute(
        "select attempt, min(timestamp) from executions where tier = ? and attempt not like 'local-%' "
        "group by attempt",
        (tier,),
    ).fetchall()
    known = dict(db.execute("select attempt, state from slurm").fetchall())
    todo = {a: t for a, t in rows if known.get(a) in (None, *SLURM_LIVE)}
    if not todo:
        return 0
    since = min(t for t in todo.values() if t)[:10] if any(todo.values()) else None
    states = ask(sorted(todo), since)
    now = datetime.now(timezone.utc).isoformat()
    changed = [(a, s, now) for a, s in states.items() if s and known.get(a) != s]
    with db:
        db.executemany("insert or replace into slurm values (?,?,?)", changed)
    return len(changed)


# ---------------------------------------------------------------------------
# Reading and deciding
# ---------------------------------------------------------------------------
def records(db: sqlite3.Connection, tier: str, run_ids=None, started: bool = False) -> list[dict]:
    """Every stored execution record of a tier (or of these runs), oldest first; with
    ``started``, also the attempts' "started" rows."""
    rows = db.execute(
        "select record from executions where tier = ? and (? or status is not ?) order by timestamp",
        (tier, int(started), STARTED),
    ).fetchall()
    out = [json.loads(r[0]) for r in rows]
    if run_ids is not None:
        wanted = set(run_ids)
        out = [r for r in out if r.get("run_id") in wanted]
    return out


def _step(rec: dict | None) -> str:
    if rec is None:
        return "before any execution finished"
    return "after the warm-up" if rec.get("warmup") else f"after repeat {rec.get('repeat')}"


def _first_error(rec: dict) -> str:
    import re

    tail = [ln.strip() for ln in (rec.get("error_tail") or "").splitlines() if ln.strip()]
    errs = [ln for ln in tail if re.search(r"error|exception|failed|what\(\)|killed", ln, re.I)]
    return (errs or tail or [f"exit {rec.get('exit_code')}"])[-1][:160]


def _invalid(rec: dict) -> str:
    v = rec.get("validation") or {}
    resid = (v.get("data_residual") or {}).get("all")
    amp, phase = v.get("amp_err_median"), v.get("phase_err_median_deg")
    bits = [
        f"amp err {amp:.3g}" if amp is not None else "",
        f"phase err {phase:.3g} deg" if phase is not None else "",
        f"data residual {resid:.3g}" if resid is not None else "",
        v.get("error", ""),
    ]
    return "invalid: " + (", ".join(b for b in bits if b) or "failed its check")


def decide(
    attempts: dict[str, list[dict]],
    repeats: int,
    stamp: str | None = None,
    slurm: dict[str, str] | None = None,
    mark_: dict | None = None,
    limit_s: float | None = None,
) -> tuple[str, str, str | None]:
    """A run's (state, reason, deciding attempt) from its attempts' records.

    The latest attempt decides: a timeout is final; a failure or an invalid answer
    needs a re-run; its final repeat recorded (passed or no verdict) on the current
    dataset is done; records that stop short are a Slurm task still running, or one
    killed (Slurm's state is the reason). A manual mark overrides: skip, or re-run
    until an attempt after the mark is done."""
    slurm = slurm or {}
    ordered = sorted(attempts.items(), key=lambda kv: max(str(r.get("timestamp", "")) for r in kv[1]))
    if mark_ and mark_.get("action") == "skip":
        return SKIPPED, f"skipped: {mark_.get('reason') or 'marked'}", None
    if not ordered:
        return TO_RUN, "", None
    att, recs = ordered[-1]
    # Executions only (an attempt's "started" marker says when it began, not what it did).
    recs = sorted(
        (r for r in recs if r.get("status") != STARTED),
        key=lambda r: (str(r.get("timestamp", "")), -1 if r.get("repeat") is None else int(r["repeat"])),
    )
    last = recs[-1] if recs else None
    timeout = next((r for r in recs if r.get("status") == "timeout"), None)
    failed = next((r for r in recs if r.get("status") == "failed"), None)
    final = next(
        (r for r in recs
         if r.get("status") == "ok" and not r.get("warmup") and int(r.get("repeat") or 0) >= repeats - 1),
        None,
    )  # fmt: skip
    if timeout:
        # A result only if the run had (close to) the time it's given now; one cut short
        # by a shorter limit (e.g. a task queued with 6 h) is run again.
        spent = sum(float(r.get("wall_s") or 0) for r in recs)
        had = float(timeout.get("budget_s") or spent)
        if limit_s and had < 0.9 * limit_s:
            state = RERUN
            reason = f"timed out at {spent / 3600:.1f} h, under the current limit ({limit_s / 3600:.3g} h)"
        else:
            state, reason = FINAL, f"timed out after {spent / 3600:.1f} h"
    elif failed:
        state, reason = RERUN, f"failed: {_first_error(failed)}"
    elif final and final.get("valid") is False:
        state, reason = RERUN, _invalid(final)
    elif final and stamp is not None and final.get("dataset_stamp") not in (None, stamp):
        state, reason = RERUN, "measured on an older version of its dataset"
    elif final:
        state, reason = DONE, ""
    else:
        s = slurm.get(att)
        if s in SLURM_LIVE:
            state, reason = RUNNING, f"running ({_step(last)})"
        elif s:
            state, reason = RERUN, f"killed by Slurm: {s} {_step(last)}"
        else:
            state, reason = RERUN, f"ended early {_step(last)} (no Slurm record)"
    if mark_ and mark_.get("action") == "rerun":
        after = str(last.get("timestamp", "")) > str(mark_.get("time", "")) if last else False
        if not (state == DONE and after):
            return RERUN, f"marked for re-run: {mark_.get('reason') or ''}".rstrip(": "), att
    return state, reason, att


def states(
    db: sqlite3.Connection,
    tier: str,
    specs,
    repeats: int,
    stamps: dict | None = None,
    limit_s: float | None = None,
) -> dict[str, dict]:
    """run id -> {state, reason, attempt, records (the deciding attempt's)} for a plan.
    ``limit_s``: the time a run is given now (timeouts well short of it are re-run)."""
    stamps = stamps or {}
    by_run: dict[str, dict[str, list[dict]]] = {}
    for rec in records(db, tier, started=True):
        by_run.setdefault(rec.get("run_id"), {}).setdefault(attempt_of(rec), []).append(rec)
    slurm = dict(db.execute("select attempt, state from slurm").fetchall())
    marks: dict[str, dict] = {}
    for run_id, action, reason, time in db.execute(
        "select run_id, action, reason, time from marks where tier = ? order by time", (tier,)
    ):
        marks[run_id] = {"action": action, "reason": reason, "time": time}
    out = {}
    for s in specs:
        m = marks.get(s.run_id)
        m = None if m and m["action"] == "clear" else m
        attempts = by_run.get(s.run_id, {})
        state, reason, att = decide(attempts, repeats, stamps.get(s.run_id), slurm, m, limit_s)
        out[s.run_id] = {"state": state, "reason": reason, "attempt": att, "records": attempts.get(att, [])}
    return out
