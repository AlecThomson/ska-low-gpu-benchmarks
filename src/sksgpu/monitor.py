"""Following a tier while it runs, and gathering its outputs afterwards.

* ``record_submission`` / ``last_submission``: what ``sksgpu submit`` sent to
  Slurm, kept in ``<results>/<tier>/jobs/submitted.jsonl``.
* ``slurm_jobs``: those jobs' state from ``sacct`` and ``squeue`` (pending
  reasons), array tasks counted per state.
* ``latest_results`` / ``tally``: each planned run's newest result on the
  current version of its dataset, counted per task and device.
* ``now_running``: what each running array task is doing, from its log.
* ``clean_log``: a run's log without the ``/usr/bin/time -v`` block and
  apptainer's INFO lines.
"""

from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}


# ---------------------------------------------------------------------------
# What was submitted
# ---------------------------------------------------------------------------
def record_submission(jobs_dir: Path, step: str, jobs: list[dict], code: str | None = None) -> None:
    jobs_dir.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(), "step": step, "code": code, "jobs": jobs}
    with open(jobs_dir / "submitted.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def last_submission(jobs_dir: Path) -> dict | None:
    f = jobs_dir / "submitted.jsonl"
    if not f.exists():
        return None
    lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else None


# ---------------------------------------------------------------------------
# Slurm state
# ---------------------------------------------------------------------------
def _range_count(spec: str) -> int:
    """Number of array tasks in a pending range like ``[1-3,5]`` or ``[0-7%4]``."""
    n = 0
    for part in spec.strip("[]").split("%")[0].split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            n += int(b) - int(a) + 1
        elif part.strip():
            n += 1
    return n


def parse_sacct(text: str) -> dict[str, list[dict]]:
    """``sacct -X -P -n -o JobID,JobName,State,Elapsed,ExitCode`` -> {job id: [task rows]}."""
    out: dict[str, list[dict]] = defaultdict(list)
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < 5:
            continue
        jid, name, state, elapsed, exitcode = parts[:5]
        base, _, task = jid.partition("_")
        state = state.split()[0] if state else ""  # "CANCELLED by 123" -> CANCELLED
        n = _range_count(task) if task.startswith("[") else 1
        out[base].append(
            {"task": task, "name": name, "state": state, "elapsed": elapsed, "exit": exitcode, "n": n}
        )
    return dict(out)


def parse_squeue(text: str) -> dict[str, str]:
    """``squeue -h -o %i|%T|%r`` -> {job id (with task): pending reason}."""
    out = {}
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) >= 3 and parts[1] == "PENDING":
            out[parts[0]] = parts[2]
    return out


def slurm_jobs(ids: list[str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """sacct rows and squeue pending reasons for these job ids (empty if Slurm isn't here)."""
    ids = [i for i in ids if i and i.isdigit()]
    if not ids or not shutil.which("sacct"):
        return {}, {}
    joined = ",".join(ids)
    acct = subprocess.run(
        ["sacct", "-X", "-P", "-n", "-j", joined, "-o", "JobID,JobName,State,Elapsed,ExitCode"],
        capture_output=True,
        text=True,
    ).stdout
    queue = ""
    if shutil.which("squeue"):
        queue = subprocess.run(
            ["squeue", "-h", "-j", joined, "-o", "%i|%T|%r"], capture_output=True, text=True
        ).stdout
    return parse_sacct(acct), parse_squeue(queue)


def job_summary(rows: list[dict], reasons: dict[str, str], job_id: str) -> tuple[str, bool]:
    """One line per job: task counts per state and pending reasons; and whether it's active."""
    counts: Counter = Counter()
    for r in rows:
        counts[r["state"]] += r["n"]
    why = sorted({v for k, v in reasons.items() if k.split("_")[0] == job_id and v and v != "None"})
    order = ["RUNNING", "PENDING", "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED"]
    bits = []
    for state in order + sorted(set(counts) - set(order)):
        if counts.get(state):
            bit = f"{counts[state]} {state.lower()}"
            if state == "PENDING" and why:
                bit += f" ({', '.join(why)})"
            bits.append(bit)
    return ", ".join(bits) or "not in sacct yet", any(s in ACTIVE for s in counts)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
def label(rec: dict) -> str:
    p = rec.get("params") or {}
    bits = [f"{k}={p[k]}" for k in ("array", "n_src", "beam", "image_size") if k in p]
    return f"{rec.get('task')}/{rec.get('tool')}/{rec.get('device')} " + " ".join(bits)


def latest_results(specs, stamps: dict, records: list[dict]) -> dict[str, dict]:
    """run id -> newest non-warmup record of each planned run, on its dataset's current version."""
    wanted = {s.run_id for s in specs}
    latest: dict[str, dict] = {}
    for r in sorted(records, key=lambda r: r.get("timestamp", "")):
        rid = r.get("run_id")
        if rid not in wanted or r.get("warmup"):
            continue
        if rid in stamps and r.get("dataset_stamp") != stamps[rid]:
            continue  # measured on an older version of the dataset
        latest[rid] = r
    return latest


def verdict(rec: dict | None) -> str:
    if rec is None:
        return "to run"
    if rec.get("status") != "ok":
        return "failed"
    v = rec.get("valid")
    return "valid" if v is True else ("invalid" if v is False else "ran")


def tally(specs, latest: dict[str, dict], rerun: bool = False) -> dict[tuple[str, str], Counter]:
    """(task, device) -> counts of valid / ran (no verdict) / invalid / failed / to run.
    With ``rerun`` (jobs still active), failed and invalid runs count as "re-run":
    they run again."""
    out: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for s in specs:
        v = verdict(latest.get(s.run_id))
        if rerun and v in ("failed", "invalid"):
            v = "re-run"
        out[(s.task, s.device)][v] += 1
    return dict(out)


def runs_left(specs, latest: dict[str, dict]) -> list:
    """Planned runs still to do: no result yet, or a failed or invalid one (those run again)."""
    return [s for s in specs if verdict(latest.get(s.run_id)) in ("to run", "failed", "invalid")]


# What makes runs of one kind take alike: the most specific first.
_SIZE_KEYS = ("beam", "n_src", "dataset", "image_size")


def _kinds(task, tool, device, params: dict) -> list[tuple]:
    sizes = tuple(params.get(k) for k in _SIZE_KEYS)
    return [
        (task, tool, device, sizes),
        (task, tool, device, params.get("beam")),
        (task, tool, device),
        (task, device),
    ]


def time_left_s(
    specs,
    latest: dict[str, dict],
    workers: int,
    history: list[dict] | None = None,
    executions: int = 1,
    running: dict[str, float] | None = None,
) -> tuple[float, int, int] | None:
    """Rough time left for the runs that can be estimated, over the array tasks working;
    how many running runs have gone past their estimate; and how many runs can't be
    estimated yet (no passed run of their task and device).

    Each run left takes ``executions`` (warm-ups + repeats) times the median wall time
    of one execution of the most alike runs that passed: the same run id, then the same
    task, tool, device, beam, source count, dataset and image size, then fewer of those
    (see ``_kinds``); for each, current results first, then ``history`` (every record of
    the tier, e.g. from before a settings change gave the runs new ids). Only the planned
    runs' tasks count (not, e.g., the simulation's records). ``running`` (run id ->
    seconds since it started) takes off the time already spent.
    None when no run left can be estimated."""

    tasks = {s.task for s in specs}

    def medians(records) -> dict:
        walls: dict = defaultdict(list)
        for r in records:
            if r.get("status") == "ok" and r.get("wall_s") is not None and r.get("task") in tasks:
                w = float(r["wall_s"])
                walls[r.get("run_id")].append(w)
                for k in _kinds(r.get("task"), r.get("tool"), r.get("device"), r.get("params") or {}):
                    walls[k].append(w)
        return {k: statistics.median(v) for k, v in walls.items()}

    left = runs_left(specs, latest)
    if not left:
        return 0.0, 0, 0
    now, past = medians(latest.values()), medians(history or [])
    running = running or {}
    total, over, unknown = 0.0, 0, 0
    for s in left:
        keys = [s.run_id, *_kinds(s.task, getattr(s, "tool", None), s.device, getattr(s, "params", {}) or {})]
        one = next((m[k] for k in keys for m in (now, past) if k in m), None)
        if one is None:
            unknown += 1
            continue
        guess = one * max(1, executions)
        spent = running.get(s.run_id, 0.0)
        over += spent > guess
        total += max(guess - spent, 0.0)
    if unknown == len(left):
        return None
    return total / max(1, workers), over, unknown


STARTING = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO sksgpu\.runner: (\S+) \S+(?: \d+)? starting (.+)$"
)


def now_running(jobs_dir: Path, job_id: str, task: str) -> tuple[str, float, str] | None:
    """The run an array task (or job) is on, seconds since its first execution (warm-up
    or repeat) started, and its run id, from the task's log."""
    pattern = f"*-{job_id}_{task}.out" if task else f"*-{job_id}.out"
    logs = sorted(jobs_dir.glob(pattern))
    if not logs:
        return None
    last, first = None, None
    for line in logs[-1].read_text(errors="replace").splitlines():
        m = STARTING.match(line)
        if m:
            if last is None or m.group(2) != last.group(2):
                first = m  # a new run's first execution
            last = m
    if not last:
        return None
    started = datetime.strptime(first.group(1), "%Y-%m-%d %H:%M:%S")
    return last.group(3).strip(), (datetime.now() - started).total_seconds(), last.group(2)


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------
_TIME_KEYS = (
    "Command being timed", "User time", "System time", "Percent of CPU", "Elapsed (wall clock)",
    "Average ", "Maximum resident", "Major (requiring", "Minor (reclaiming", "Voluntary context",
    "Involuntary context", "Swaps", "File system", "Socket messages", "Signals delivered",
    "Page size", "Exit status",
)  # fmt: skip


def clean_log(text: str) -> list[str]:
    """A run log without the /usr/bin/time -v block and apptainer's INFO lines."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if line.startswith("INFO:") or (line[:1] in " \t" and s.startswith(_TIME_KEYS)):
            continue
        out.append(line)
    return out


def failure_text(rec: dict, lines: int = 20) -> str:
    """A failed or invalid run: its label, exit code, validation and the end of its log."""
    head = f"== {rec.get('run_id')}  {label(rec)}  status={rec.get('status')} exit={rec.get('exit_code')}"
    if rec.get("validation"):
        head += f"\n   validation: {rec['validation']}"
    path = Path(str(rec.get("log", "")))
    try:
        body = clean_log(path.read_text(errors="replace"))[-lines:]
    except OSError:
        body = (rec.get("error_tail") or "(log not found)").splitlines()[-lines:]
    return head + "\n" + "\n".join("   " + b for b in body)


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")
