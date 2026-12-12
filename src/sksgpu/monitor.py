"""Following a tier while it runs, and gathering its outputs afterwards.

* ``record_submission`` / ``last_submission``: what ``sksgpu submit`` sent to
  Slurm, kept in ``<results>/<tier>/jobs/submitted.jsonl``.
* ``slurm_jobs``: those jobs' state from ``sacct`` and ``squeue`` (pending
  reasons), array tasks counted per state, and whether Slurm answered.
* ``latest_results`` / ``tally``: each planned run's newest result on the
  current version of its dataset, counted per task and device.
* ``queued_run_ids``: runs whose array task is still pending or running, so
  ``submit`` doesn't queue them again.
* ``now_running``: what each running array task is doing, from its log.
* ``clean_log``: a run's log without the ``/usr/bin/time -v`` block and
  apptainer's INFO lines.
"""

from __future__ import annotations

import contextlib
import getpass
import json
import logging
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}


# ---------------------------------------------------------------------------
# What was submitted
# ---------------------------------------------------------------------------
def record_submission(jobs_dir: Path, step: str, jobs: list[dict], code: str | None = None) -> None:
    jobs_dir.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(timezone.utc).isoformat(), "step": step, "code": code, "jobs": jobs}
    with open(jobs_dir / "submitted.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def submissions(jobs_dir: Path) -> list[dict]:
    """Every `sksgpu submit` recorded for a tier, oldest first."""
    f = jobs_dir / "submitted.jsonl"
    if not f.exists():
        return []
    out = []
    for ln in f.read_text().splitlines():
        if ln.strip():
            with contextlib.suppress(ValueError):
                out.append(json.loads(ln))
    return out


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
    """``squeue -h -o %i|%T|%r`` -> {job id (with task): pending reason, or "" when not
    pending}: every job Slurm still has queued or running."""
    out = {}
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) >= 3:
            out[parts[0]] = parts[2] if parts[1] == "PENDING" else ""
    return out


SLURM_TIMEOUT_S = 30


def _ask(cmd: list[str]) -> tuple[str, str | None]:
    """A Slurm command's output, and an error if it didn't answer (timed out or failed)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=SLURM_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "", f"{cmd[0]} didn't answer within {SLURM_TIMEOUT_S} s"
    except OSError as exc:
        return "", f"{cmd[0]}: {exc}"
    if out.returncode != 0:
        tail = (out.stderr.strip().splitlines() or [""])[-1][:200]
        return "", f"{cmd[0]} failed (exit {out.returncode}): {tail}"
    return out.stdout, None


def slurm_jobs(ids: list[str]) -> tuple[dict[str, list[dict]], dict[str, str], str | None]:
    """sacct rows and squeue entries for these job ids, and an error when Slurm didn't
    answer (then the rows are missing, not finished). Empty, no error, without Slurm here."""
    ids = [i for i in ids if i and i.isdigit()]
    if not ids or not shutil.which("sacct"):
        return {}, {}, None
    joined = ",".join(ids)
    acct, err = _ask(["sacct", "-X", "-P", "-n", "-j", joined, "-o", "JobID,JobName,State,Elapsed,ExitCode"])
    queue = ""
    if shutil.which("squeue"):
        queue, qerr = _ask(["squeue", "-h", "-j", joined, "-o", "%i|%T|%r"])
        err = err or qerr
    return parse_sacct(acct), parse_squeue(queue), err


_IDS = re.compile(r"\bids=\(([^)]*)\)")


def parse_task_lines(text: str) -> dict[tuple[str, int], str]:
    """``squeue -h -r -o %i|%T`` -> {(job id, array index): state}, for array tasks."""
    out = {}
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2 and "_" in parts[0]:
            job, _, index = parts[0].partition("_")
            if index.isdigit():
                out[(job, int(index))] = parts[1]
    return out


def script_run_ids(script: str) -> list[str] | None:
    """The run ids an array job script hands its tasks (the ``ids=(...)`` line that
    ``slurm.array_job`` writes), or None if it has none."""
    m = _IDS.search(script)
    return m.group(1).split() if m else None


def queued_run_ids(jobs_dir: Path, tier: str) -> tuple[dict[str, str], list[str], str | None]:
    """Runs whose array task (from an earlier ``submit`` of this tier) Slurm still has
    pending or running: {run id: "<job>_<index> <state>"}. Also the arrays whose run ids
    couldn't be read, and an error when Slurm didn't answer (then nothing is known to be
    queued). Empty, no error, without Slurm here.

    A run gets a database row only once its task starts, so without this a queued run
    looks "to run" and ``submit`` would queue it again."""
    names = {f"sksgpu-{tier}-cpu", f"sksgpu-{tier}-gpu"}
    arrays = {}  # job id -> its run ids (None: not recorded; read from Slurm's copy of the script)
    for sub in submissions(jobs_dir):
        for job in sub.get("jobs") or []:
            if job.get("array") and job.get("name") in names and str(job.get("id") or "").isdigit():
                arrays[str(job["id"])] = job.get("run_ids")
    if not arrays or not shutil.which("squeue"):
        return {}, [], None
    text, err = _ask(["squeue", "-h", "-r", "-u", getpass.getuser(), "-o", "%i|%T"])
    if err:
        return {}, [], err
    live = {k: v for k, v in parse_task_lines(text).items() if k[0] in arrays and v in ACTIVE}
    out, unread = {}, []
    for job in sorted({j for j, _ in live}):
        ids = arrays[job]
        if ids is None:  # submitted before run ids were recorded
            script, serr = _ask(["scontrol", "write", "batch_script", job, "-"])
            ids = None if serr else script_run_ids(script)
        if not ids:
            unread.append(job)
            continue
        for (j, index), state in live.items():
            if j == job and index < len(ids):
                out[ids[index]] = f"{job}_{index} {state.lower()}"
    return out, unread, None


def slurm_states(job_ids: list[str], since: str | None = None) -> dict[str, str]:
    """{job id: Slurm state} for these jobs (array tasks by their own job id), from
    sacct, from ``since`` (a date; sacct otherwise lists only today's jobs). Empty
    if Slurm isn't here or doesn't answer."""
    ids = [i for i in job_ids if i and str(i).isdigit()]
    if not ids or not shutil.which("sacct"):
        return {}
    cmd = ["sacct", "-X", "-P", "-n", "-o", "JobIDRaw,State", "-j", ",".join(ids)]
    if since:
        cmd += ["-S", since]
    out, err = _ask(cmd)
    if err:
        log.warning("%s", err)
    states = {}
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) >= 2 and parts[1]:
            states[parts[0]] = parts[1].split()[0]  # "CANCELLED by 123" -> CANCELLED
    return states


def job_summary(rows: list[dict], reasons: dict[str, str], job_id: str) -> tuple[str, bool]:
    """One line per job: task counts per state and pending reasons; and whether it may
    still be active. A job is finished only when sacct has rows for it, all in a final
    state, and squeue no longer lists it: no rows (not in sacct yet, or Slurm didn't
    answer) is not finished."""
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
    queued = any(k.split("_")[0] == job_id for k in reasons)
    active = not counts or queued or any(s in ACTIVE for s in counts)
    return ", ".join(bits) or "not in sacct yet", active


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
        # Warm-ups don't count, except a timeout or failure in one: the run's only result.
        if rid not in wanted or (r.get("warmup") and r.get("status") not in ("timeout", "failed")):
            continue
        if rid in stamps and r.get("dataset_stamp") != stamps[rid]:
            continue  # measured on an older version of the dataset
        latest[rid] = r
    return latest


def verdict(rec: dict | None) -> str:
    if rec is None:
        return "to run"
    if rec.get("status") == "timeout":
        return "timeout"  # took longer than its time budget: a result, not re-run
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
