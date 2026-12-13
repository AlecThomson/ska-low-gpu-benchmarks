"""Execute benchmark runs: warm-up + repeats, timing, resource sampling, JSONL records.

A :class:`RunSpec` is tool-agnostic: an argv template with ``{placeholders}``
(``{ms}``, ``{out}``, ``{threads}``, ...) filled in at execution time, once the
dataset has been staged and the per-run output directory exists. That keeps
the plan independent of which node or job array task runs it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class RunSpec:
    task: str
    tool: str
    device: str  # cpu | gpu
    params: dict  # every parametric axis + dataset parameters
    argv: list[str]  # template, see module docstring
    container: str | None = None  # key in tools.yaml `containers`, or None for PATH
    dataset: str | None = None  # dataset name to stage before the run
    variant: str = "release"
    parser: str = "none"  # key in parsers.PARSERS
    setup: list[list[str]] = field(default_factory=list)  # untimed, before every repeat
    setup_in_container: bool = False  # run `setup` inside the tool's container
    json_output: str | None = None  # a JSON file the tool writes; attached to the record
    env: dict = field(default_factory=dict)
    validate: dict | None = None  # see validate.py
    use_gpu: bool = False  # needs the container's GPU flag
    shell: bool = False  # run argv[0] through bash -c (pipelines)
    # Room the run needs, as a multiple of its dataset's size: the dataset plus its working
    # files (e.g. WSClean's reordered copy, the model it writes). Picks local disk or spill.
    stage_factor: float = 1.0

    @property
    def run_id(self) -> str:
        """Stable id from what is measured (not where), so runs resume across jobs."""
        key = json.dumps(
            {
                "task": self.task,
                "tool": self.tool,
                "device": self.device,
                "variant": self.variant,
                "params": {k: self.params[k] for k in sorted(self.params)},
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(key.encode()).hexdigest()[:12]

    def label(self) -> str:
        p = self.params
        bits = [f"{k}={p[k]}" for k in ("array", "n_chan", "n_time", "n_src", "beam", "image_size") if k in p]
        tag = "" if self.variant == "release" else f" [{self.variant}]"
        return f"{self.task}/{self.tool}/{self.device} " + " ".join(bits) + tag


# ---------------------------------------------------------------------------
# Host / environment capture
# ---------------------------------------------------------------------------
def _run_quiet(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model() -> str:
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def gpu_info(vendor: str = "nvidia") -> list[dict]:
    if vendor == "nvidia" and shutil.which("nvidia-smi"):
        out = _run_quiet(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
        )
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0], "memory_mb": parts[1], "driver": parts[2]})
        return gpus
    if vendor == "amd" and shutil.which("rocm-smi"):
        return [{"name": _run_quiet(["rocm-smi", "--showproductname"])[:200]}]
    return []


def host_info(vendor: str = "nvidia") -> dict:
    return {
        "hostname": socket.gethostname(),
        "cpu_model": cpu_model(),
        "n_cpu": os.cpu_count(),
        "gpus": gpu_info(vendor),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Resource sampling
# ---------------------------------------------------------------------------
class GpuSampler:
    """Sample GPU utilisation, memory and power in the background (nvidia-smi / rocm-smi)."""

    def __init__(self, vendor: str = "nvidia", interval_ms: int = 200):
        self.vendor = vendor
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float, float, float]] = []  # t, util %, mem MB, power W
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def __enter__(self):
        if self.vendor == "nvidia" and shutil.which("nvidia-smi"):
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                    f"-lms={self.interval_ms}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._thread = threading.Thread(target=self._read_nvidia, daemon=True)
            self._thread.start()
        elif self.vendor == "amd" and shutil.which("rocm-smi"):
            self._thread = threading.Thread(target=self._poll_amd, daemon=True)
            self._thread.start()
        return self

    def _read_nvidia(self):
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            try:
                self.samples.append((time.monotonic(), float(parts[0]), float(parts[1]), float(parts[2])))
            except (ValueError, IndexError):
                continue

    def _poll_amd(self):
        while not self._stop.is_set():
            out = _run_quiet(["rocm-smi", "--showuse", "--showpower", "--showmemuse", "--json"])
            with contextlib.suppress(ValueError, KeyError, StopIteration):
                card = next(iter(json.loads(out).values()))
                util = float(card.get("GPU use (%)", "nan"))
                power = float(next(v for k, v in card.items() if "Power" in k))
                mem = float(card.get("GPU Memory Allocated (VRAM%)", "nan"))
                self.samples.append((time.monotonic(), util, mem, power))
            self._stop.wait(self.interval_ms / 1000)

    def __exit__(self, *exc):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=5)
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict | None:
        if not self.samples:
            return None
        t = [s[0] for s in self.samples]
        util = [s[1] for s in self.samples]
        mem = [s[2] for s in self.samples]
        pwr = [s[3] for s in self.samples]
        energy = sum(0.5 * (pwr[i] + pwr[i - 1]) * (t[i] - t[i - 1]) for i in range(1, len(t)))
        return {
            "util_mean_pct": sum(util) / len(util),
            "util_max_pct": max(util),
            "mem_max": max(mem),
            "power_mean_w": sum(pwr) / len(pwr),
            "energy_j": energy,
            "n_samples": len(t),
        }


def rapl_energy_uj() -> int | None:
    """Total package energy counter (Intel/AMD RAPL via powercap), if readable."""
    total, found = 0, False
    for p in Path("/sys/class/powercap").glob("intel-rapl:*/energy_uj"):
        if p.parent.name.count(":") != 1:
            continue  # sub-zones (core, dram) are included in the package
        with contextlib.suppress(OSError, ValueError):
            total += int(p.read_text())
            found = True
    return total if found else None


def loadavg_1m() -> float | None:
    try:
        return os.getloadavg()[0]
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Command assembly
# ---------------------------------------------------------------------------
def fill(template: list[str], ctx: dict) -> list[str]:
    out = []
    for arg in template:
        try:
            out.append(arg.format_map(ctx))
        except KeyError as e:
            raise KeyError(f"no value for placeholder {e} in {arg!r}") from None
    return out


def wrap_command(spec: RunSpec, argv: list[str], tools_cfg: dict) -> list[str]:
    """Add the container around a filled argv (Slurm's cgroup does the CPU pinning)."""
    cmd = list(argv)
    if spec.shell:
        cmd = ["bash", "-c", " ".join(cmd)]
    sif = container_path(tools_cfg, spec.container, spec.device)
    if sif:
        ap = tools_cfg.get("apptainer") or {}
        flags = []
        if spec.use_gpu:
            vendor = tools_cfg.get("gpu_vendor", "nvidia")
            flags.append(
                ap.get("gpu_flag_nvidia", "--nv") if vendor == "nvidia" else ap.get("gpu_flag_amd", "--rocm")
            )
        for b in ap.get("binds") or []:
            if "${" not in b:
                flags += ["-B", b]
        # EveryBeam finds its data via EVERYBEAM_DATADIR, else CONDA_PREFIX or
        # VIRTUAL_ENV, which apptainer passes in from the host: pin it to the image's.
        # OMP_PROC_BIND must not be true: OpenMP then pins the main thread to one CPU
        # when it starts, and every thread started from it after that (DP3's, wgridder's,
        # Radler's) inherits that one CPU. --env overrides what the image sets.
        env = {**CONTAINER_ENV, **(ap.get("env") or {})}
        for k, v in env.items():
            flags += ["--env", f"{k}={v}"]
        cmd = [ap.get("binary", "apptainer"), "exec", *flags, sif, *cmd]
    return cmd


def container_path(tools_cfg: dict, key: str | None, device: str) -> str | None:
    """SIF for a tool; an entry may be one path or {cpu: path, gpu: path} (per-cluster builds)."""
    if not key:
        return None
    entry = (tools_cfg.get("containers") or {}).get(key)
    if isinstance(entry, dict):
        entry = entry.get(device) or entry.get("gpu") or entry.get("cpu")
    return entry


_BUILD_INFO: dict[str, dict] = {}


def build_info(tools_cfg: dict, key: str | None, device: str) -> dict | None:
    """The image's /opt/sksgpu-build.json (compiler flags, source refs), cached per SIF."""
    sif = container_path(tools_cfg, key, device)
    if not sif or "${" in sif or not Path(sif).exists():
        return None
    if sif not in _BUILD_INFO:
        ap = (tools_cfg.get("apptainer") or {}).get("binary", "apptainer")
        text = _run_quiet([ap, "exec", sif, "cat", "/opt/sksgpu-build.json"])
        try:
            _BUILD_INFO[sif] = json.loads(text) if text else {}
        except ValueError:
            _BUILD_INFO[sif] = {}
        _BUILD_INFO[sif]["sif"] = sif
    return _BUILD_INFO[sif]


def available_cpus() -> int:
    """CPUs this process may use (the Slurm allocation, not the whole node)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def allocated_gpus(device: str) -> int:
    """GPUs this job may use: 0 for CPU runs, else from Slurm / CUDA_VISIBLE_DEVICES."""
    if device != "gpu":
        return 0
    for key in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS"):
        val = os.environ.get(key, "")
        if val.isdigit():
            return int(val)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis and vis not in ("-1", "NoDevFiles"):
        return len([v for v in vis.split(",") if v.strip()])
    return 1


def threads_for(spec: RunSpec, cluster: dict) -> int:
    """Threads for a run: every CPU its task was given (or ``host_threads``, if set)."""
    dev = cluster.get(spec.device) or {}
    n = int(dev.get("host_threads") or available_cpus())
    return max(1, min(n, available_cpus()))


# Set in every container run (config apptainer.env adds to or overrides these).
CONTAINER_ENV = {"EVERYBEAM_DATADIR": "/opt/everybeam/share/everybeam", "OMP_PROC_BIND": "false"}


def thread_env(n: int) -> dict:
    keys = (
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    return {k: str(n) for k in keys}


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
@dataclass
class RunContext:
    cfg: object  # sksgpu.config.Config
    results_file: Path
    log_dir: Path  # logs, kept (results storage)
    work_dir: Path | None = None  # run outputs, on fast storage; deleted after each run
    keep_outputs: bool = False
    repeats: int = 3
    warmup: int = 1
    dry_run: bool = False
    extra: dict = field(default_factory=dict)  # placeholder values (skymodel dir, beam data, ...)
    timeout_s: float | None = None  # time budget per run, all executions (default: cluster.timeout_s)


def done_run_ids(results_file: Path, repeats: int, stamps: dict[str, str | None] | None = None) -> set[str]:
    """Run ids whose last attempt got through: its final repeat (``repeats - 1``) ran,
    passed (or had no verdict) and was recorded, or it timed out. Repeats don't add
    up across attempts: an attempt killed before its final repeat's record (e.g. by
    Slurm during validation) leaves the run to do again.

    ``stamps`` maps run ids to the current version of their dataset: a result
    counts only if it was measured on that version, so re-simulated data (e.g.
    with other corruption settings) are run again."""
    stamps = stamps or {}
    done: set[str] = set()
    files = [results_file] if results_file.is_file() else []
    files += [f for f in results_file.parent.glob("*.jsonl") if f != results_file]
    for f in files:
        for line in f.read_text().splitlines():
            with contextlib.suppress(ValueError):
                r = json.loads(line)
                rid = r.get("run_id")
                if rid in stamps and r.get("dataset_stamp") != stamps[rid]:
                    continue
                # Invalid results (wrong answer) are run again, like failures. A timeout
                # is final: the run takes longer than its budget, and would again.
                if r.get("status") == "timeout" or (
                    r.get("status") == "ok"
                    and not r.get("warmup")
                    and r.get("valid") is not False
                    and int(r.get("repeat", -1)) >= repeats - 1
                ):
                    done.add(rid)
    return done


def _time_wrapper() -> list[str]:
    gnu_time = shutil.which("time", path="/usr/bin:/bin")
    return [gnu_time, "-v"] if gnu_time else []


def _parse_gnu_time(stderr_tail: str) -> dict:
    out = {}
    for line in stderr_tail.splitlines():
        line = line.strip()
        if line.startswith("Maximum resident set size (kbytes):"):
            out["max_rss_mb"] = int(line.rsplit(":", 1)[1]) / 1024
        elif line.startswith("Percent of CPU this job got:"):
            out["cpu_percent"] = float(line.rsplit(":", 1)[1].strip().rstrip("%") or 0)
    return out


SLURM_MARGIN_S = 600  # time kept back to write the record before Slurm's limit


def parse_slurm_time(text: str) -> float | None:
    """Seconds in a Slurm duration ("1-02:03:04", "02:03:04", "03:04"); None for
    UNLIMITED, NOT_SET or anything else."""
    text = text.strip()
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        if not d.isdigit():
            return None
        days = int(d)
    parts = text.split(":")
    if not parts or not all(p.isdigit() for p in parts) or len(parts) > 3:
        return None
    secs = 0
    for p in parts:
        secs = secs * 60 + int(p)
    if len(parts) == 1:
        secs *= 60  # minutes
    return days * 86400 + secs


def slurm_time_left_s() -> float | None:
    """Time this Slurm job (or array task) has left, or None outside Slurm."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not shutil.which("squeue"):
        return None
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=20
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    lines = out.stdout.split()
    return parse_slurm_time(lines[0]) if out.returncode == 0 and lines else None


def memory_limit_bytes() -> int | None:
    """The job's memory limit: the smaller of Slurm's --mem and this process's cgroup limit."""
    limits = []
    mb = os.environ.get("SLURM_MEM_PER_NODE", "")
    if mb.isdigit():
        limits.append(int(mb) << 20)
    with contextlib.suppress(OSError):
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hier, controllers, path = (line.split(":", 2) + ["", ""])[:3]
            if hier == "0":  # cgroup v2
                f = Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.max"
            elif "memory" in controllers.split(","):  # cgroup v1
                f = Path("/sys/fs/cgroup/memory") / path.lstrip("/") / "memory.limit_in_bytes"
            else:
                continue
            with contextlib.suppress(OSError):
                text = f.read_text().strip()
                if text.isdigit() and int(text) < 1 << 60:
                    limits.append(int(text))
    return min(limits) if limits else None


def session_rss(sid: int) -> int:
    """Resident memory (bytes) of every process in session ``sid``, from /proc."""
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            fields = stat[stat.rindex(")") + 2 :].split()  # state ppid pgrp session ...
            if int(fields[3]) != sid:
                continue
            total += int(Path(f"/proc/{d}/statm").read_text().split()[1]) * page
        except (OSError, ValueError, IndexError):
            continue
    return total


def _kill_group(pgid: int, grace: float = 5.0) -> None:
    """SIGTERM a process group, then SIGKILL whatever is left after ``grace`` seconds."""
    import signal

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            os.killpg(pgid, 0)  # raises ProcessLookupError once the group is gone
            time.sleep(0.1)
        os.killpg(pgid, signal.SIGKILL)


def run_guarded(cmd, *, env, cwd, stdout, timeout: float | None, mem_limit: int | None, poll: float = 0.5):
    """Run ``cmd`` in its own session; kill the whole session if it runs past ``timeout``
    or its processes together exceed ``mem_limit`` bytes. Returns (exit code or "oom" /
    "timeout", peak RSS in bytes or None)."""
    proc = subprocess.Popen(
        cmd, env=env, cwd=cwd, stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True
    )
    t0 = time.monotonic()
    peak = 0
    reason = None
    while True:
        try:
            code = proc.wait(timeout=poll)
            break
        except subprocess.TimeoutExpired:
            pass
        if mem_limit:
            rss = session_rss(proc.pid)
            peak = max(peak, rss)
            if rss > mem_limit:
                reason = "oom"
        if reason is None and timeout and time.monotonic() - t0 > timeout:
            reason = "timeout"
        if reason:
            _kill_group(proc.pid)
            proc.wait()
            break
    _kill_group(proc.pid, grace=1.0)  # anything the tool left running in its session
    return (reason or code), (peak or None)


def execute(
    spec: RunSpec, ctx: RunContext, placeholders: dict, meta: dict | None = None, on_record=None
) -> list[dict]:
    """Run one spec (warm-up + repeats). Returns the records written. ``on_record`` is
    called with each record as soon as it's written (e.g. to store it in the database)."""
    from . import parsers, validate

    cfg = ctx.cfg
    cluster = cfg.cluster
    threads = threads_for(spec, cluster)
    log_dir = ctx.log_dir / spec.run_id
    out_dir = (ctx.work_dir / spec.run_id) if ctx.work_dir else log_dir
    values = {**ctx.extra, **placeholders, "out": str(out_dir), "threads": threads}
    if not values.get("temp_dir"):  # temporary files next to the staged copy, else in the run's own dir
        values["temp_dir"] = str(out_dir)
    argv = fill(spec.argv, values)
    cmd = wrap_command(spec, argv, cfg.tools)
    setup = [fill(s, values) for s in spec.setup]
    if spec.setup_in_container:
        bare = RunSpec(**{**asdict(spec), "shell": False})
        setup = [wrap_command(bare, s, cfg.tools) for s in setup]
    if ctx.dry_run:
        print(f"[dry-run] {spec.run_id} {spec.label()}\n    {shlex.join(cmd)}")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **thread_env(threads), **{k: str(v).format_map(values) for k, v in spec.env.items()}}
    vendor = cfg.tools.get("gpu_vendor", "nvidia")
    host = host_info(vendor)
    # One budget for the whole run (warm-up + repeats), so a run that can't finish is
    # recorded as a timeout before Slurm's time limit kills the task unrecorded.
    budget = float(ctx.timeout_s or cluster.get("timeout_s", 82800))
    left = slurm_time_left_s()
    if left is not None:
        budget = max(1.0, min(budget, left - SLURM_MARGIN_S))  # never past the task's limit
    deadline = time.monotonic() + budget
    limit = memory_limit_bytes()
    mem_limit = int(limit * float(cluster.get("mem_fraction", 0.9))) if limit else None
    records = []
    total = ctx.warmup + ctx.repeats
    for i in range(total):
        is_warmup = i < ctx.warmup
        for s in setup:
            subprocess.run(s, env=env, cwd=out_dir, check=False, capture_output=True)
        log_file = log_dir / f"{'warmup' if is_warmup else 'repeat'}{i}.log"
        load_before = loadavg_1m()
        e0 = rapl_energy_uj()
        t0 = time.perf_counter()
        log.info(
            "%s %s starting %s",
            spec.run_id,
            "warmup" if is_warmup else f"repeat {i - ctx.warmup}",
            spec.label(),
        )
        peak = None
        timeout = max(0.1, deadline - time.monotonic())  # what is left of the budget
        with GpuSampler(vendor) as sampler, open(log_file, "w") as lf:
            try:
                code, peak = run_guarded(
                    _time_wrapper() + cmd,
                    env=env,
                    cwd=out_dir,
                    stdout=lf,
                    timeout=timeout,
                    mem_limit=mem_limit,
                )
            except FileNotFoundError as exc:
                lf.write(f"\n[sksgpu] {exc}\n")
                code = 127
            if code in ("oom", "timeout"):
                what = (
                    f"used more than {mem_limit / 2**30:.1f} GiB (runner.mem_fraction of the job's memory)"
                    if code == "oom"
                    else f"ran past its time budget ({budget:.0f} s for all its executions)"
                )
                lf.write(f"\n[sksgpu] killed: the run {what}\n")
        wall = time.perf_counter() - t0
        # A long run is measured once: if its first execution took longer than
        # cluster.long_run_s, that execution is the measurement (no warm-up, no repeats).
        once = i == 0 and code == 0 and total > 1 and wall > float(cluster.get("long_run_s", 1800))
        if once:
            is_warmup = False
        e1 = rapl_energy_uj()
        load_after = loadavg_1m()
        text = log_file.read_text(errors="replace")
        internal = parsers.parse(spec.parser, text)
        rec = {
            "run_id": spec.run_id,
            "task": spec.task,
            "tool": spec.tool,
            "device": spec.device,
            "variant": spec.variant,
            "params": spec.params,
            **(meta or {}),
            "repeat": ctx.repeats - 1 if once else i - ctx.warmup,
            "measured_once": once,
            "warmup": is_warmup,
            # A timeout is a result (the run takes longer than the budget), not a failure.
            "status": "ok" if code == 0 else ("timeout" if code == "timeout" else "failed"),
            "exit_code": code,
            "wall_s": wall,
            "budget_s": budget,  # the time this run had, all executions
            "peak_rss_gb": round(peak / 2**30, 2) if peak else None,
            "internal": internal,
            **_parse_gnu_time(text[-4000:]),
            "gpu": sampler.summary() if spec.device == "gpu" else None,
            "cpu_energy_j": (e1 - e0) / 1e6 if (e0 is not None and e1 is not None and e1 >= e0) else None,
            "threads": threads,
            "load_before": load_before,
            "load_after": load_after,
            "allocated_cpus": available_cpus(),
            "allocated_gpus": allocated_gpus(spec.device),
            "log": str(log_file),
            "cmd": shlex.join(cmd),
            "host": host,
            "versions": cfg.tools.get("versions"),
            "build": build_info(cfg.tools, spec.container, spec.device),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if code != 0:
            rec["error_tail"] = text[-2000:]
        if spec.json_output and code == 0:
            jpath = Path(spec.json_output.format_map(values))
            with contextlib.suppress(OSError, ValueError):
                rec["json"] = json.loads(jpath.read_text())
        if not is_warmup and (i == total - 1 or once) and code == 0 and spec.validate:
            try:
                rec["validation"] = validate.run(spec.validate, values)
                ok = rec["validation"].get("ok")
                rec["valid"] = None if ok is None else bool(ok)  # None: measured, not a pass/fail gate
            except Exception as exc:  # noqa: BLE001 - recorded, never fatal
                rec["validation"] = {"ok": False, "error": repr(exc)}
                rec["valid"] = False
        records.append(rec)
        with open(ctx.results_file, "a") as f:  # the backup copy
            f.write(json.dumps(rec, default=str) + "\n")
        if on_record:
            try:
                on_record(rec)
            except Exception as exc:  # noqa: BLE001 - the backup file has it; `sksgpu db import` loads it
                log.warning("couldn't store %s in the results database: %s", spec.run_id, exc)
        log.info(
            "%s %s %s: %.2f s (%s)",
            spec.run_id,
            "warmup" if is_warmup else f"repeat {i - ctx.warmup}",
            spec.label(),
            wall,
            rec["status"],
        )
        if code != 0:
            log.error("run failed (exit %s); see %s", code, log_file)
            break  # no point repeating a failing command
        if once:
            log.info("%s took %.0f s: measured once", spec.run_id, wall)
            break
    if ctx.work_dir and out_dir != log_dir and not ctx.keep_outputs:
        # Keep small outputs (setup logs, JSON, calibration solutions) next to the logs; drop the rest.
        for f in out_dir.glob("*"):
            if (
                f.is_file()
                and f.suffix in (".log", ".json", ".ini", ".txt", ".h5", ".fits")
                and f.stat().st_size < 10_000_000
            ):
                shutil.copy2(f, log_dir / f.name)
        shutil.rmtree(out_dir, ignore_errors=True)
    return records


def group_by_dataset(specs: list[RunSpec]) -> list[tuple[str | None, list[RunSpec]]]:
    groups: dict[str | None, list[RunSpec]] = {}
    for s in specs:
        groups.setdefault(s.dataset, []).append(s)
    return sorted(groups.items(), key=lambda kv: (kv[0] is None, str(kv[0])))


def shard(specs: list, index: int, count: int) -> list:
    """Shard ``index`` of ``count``: runs index, index + count, ... (`submit` makes one
    array task per run, so each task gets one run)."""
    return specs[index::count]


def spec_to_json(spec: RunSpec) -> dict:
    d = asdict(spec)
    d["run_id"] = spec.run_id
    return d
