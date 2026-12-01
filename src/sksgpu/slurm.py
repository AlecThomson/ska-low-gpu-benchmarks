"""Slurm jobs for the CPU nodes and the GPU nodes (one Slurm instance).

Everything is submitted from a login node:

* benchmark job arrays, one per device; each task runs
  ``sksgpu run --tier T --device D --shard i/N``. Shards are dataset groups,
  so a job stages its datasets onto node-local storage (``storage.fast``) once;
* single jobs: the smoke test, the simulation and the visibility probes.

Runs are resumable, so resubmitting only does what's missing.

Job scripts ``cd`` into the code. That is this clone or, when the compute
nodes can't see it (``sksgpu probe`` finds out), a mirror under
``storage.archive`` (``cluster.mirror_code``).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import ConfigError, optional_env

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Job:
    name: str
    device: str  # cpu | gpu (picks partition, gres, defaults)
    command: str  # shell command(s) run after `cd <code>`
    log: str  # --output path (Slurm patterns allowed)
    cpus: int | None = None
    mem: str | None = None
    time: str | None = None
    qos: str | None = None
    array: int | None = None  # number of array tasks
    dependency: str | None = None  # e.g. "afterok:123"
    extra: list[str] = field(default_factory=list)


def module_list(cluster: dict) -> list[str]:
    """Modules to load in jobs: a list, or a space/comma-separated string."""
    mods = cluster.get("modules") or []
    if isinstance(mods, str):
        mods = mods.replace(",", " ").split()
    return [m for m in mods if m and "${" not in m]


def sksgpu_command(code_dir: Path | None = None) -> str:
    """How jobs call sksgpu: the clone's venv directly (no uv needed on compute
    nodes), or `uv run` for a mirrored copy that builds its own venv."""
    venv = (code_dir or REPO) / ".venv" / "bin" / "sksgpu"
    if code_dir is None or code_dir == REPO:
        return shlex.quote(str(venv))
    return "uv run sksgpu"


def venv_python_problem(repo: Path | None = None) -> str | None:
    """Warn if the venv's interpreter lives under $HOME (which compute nodes may not mount)."""
    py = (repo or REPO) / ".venv" / "bin" / "python"
    if not py.exists():
        return f"no virtualenv at {py.parent.parent}: run `uv sync` in the repo"
    real = py.resolve()
    home = Path(os.path.expanduser("~")).resolve()
    if home in real.parents:
        return (
            f"the venv's Python is {real}, under $HOME, which compute nodes may not see. Rebuild it on a "
            "shared disk: export UV_PYTHON_INSTALL_DIR=<work disk>/uv-python "
            "UV_CACHE_DIR=<work disk>/uv-cache (e.g. in ~/.bashrc), then "
            "`rm -rf .venv && uv sync --python-preference only-managed`"
        )
    return None


def _account(cfg) -> str:
    account = optional_env(cfg.cluster.get("account"))
    if not account:
        raise ConfigError("cluster.account (-A) is not set: put SKSGPU_SLURM_ACCOUNT=<account> in .env")
    return account


def render_job(cfg, job: Job, code_dir: Path | None = None, env_setup: str = "") -> str:
    """The full sbatch script for ``job``."""
    cl = cfg.cluster
    dev = cl.get(job.device) or {}
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job.name}",
        f"#SBATCH --account={_account(cfg)}",
    ]
    # Partition, QOS and cluster are optional: unset means the Slurm default.
    for key, value in (
        ("clusters", optional_env(dev.get("clusters"))),
        ("partition", optional_env(dev.get("partition"))),
        ("qos", optional_env(job.qos) if job.qos is not None else optional_env(dev.get("qos"))),
    ):
        if value:
            lines.append(f"#SBATCH --{key}={value}")
    lines += [
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={int(job.cpus or dev.get('cpus_per_task', 32))}",
        f"#SBATCH --mem={job.mem or dev.get('mem', '64G')}",
        f"#SBATCH --time={job.time or dev.get('time', '06:00:00')}",
        f"#SBATCH --output={job.log}",
    ]
    if job.array:
        lines.append(f"#SBATCH --array=0-{job.array - 1}")
    if job.device == "gpu" and dev.get("gres"):
        lines.append(f"#SBATCH --gres={dev['gres']}")
    if dev.get("exclusive", cl.get("exclusive", False)):
        lines.append("#SBATCH --exclusive")
    if job.dependency:
        lines.append(f"#SBATCH --dependency={job.dependency}")
    lines += [f"#SBATCH {x}" for x in list(dev.get("extra_sbatch") or []) + job.extra]
    # Jobs find the same site settings and .env as the submitting shell, even
    # where sbatch doesn't pass the environment on.
    carry = []
    for var in ("SKSGPU_SITE", "SKSGPU_ENV_FILE"):
        if os.environ.get(var):
            carry.append(f"export {var}={shlex.quote(os.environ[var])}")
    if not os.environ.get("SKSGPU_ENV_FILE") and getattr(cfg, "env_file", None):
        carry.append(f"export SKSGPU_ENV_FILE={shlex.quote(str(cfg.env_file))}")
    body = [
        "",
        "set -euo pipefail",
        *[f"module load {m}" for m in module_list(cl)],
        *carry,
        env_setup,
        f"cd {shlex.quote(str(code_dir or REPO))}",
        'echo "node: $(hostname)  job: ${SLURM_JOB_ID:-}  task: ${SLURM_ARRAY_TASK_ID:-}"',
        "nvidia-smi || true" if job.device == "gpu" else "",
        job.command,
        "",
    ]
    return "\n".join(lines + [b for b in body if b != ""] + [""])


def tier_qos(cfg, tier: str, device: str) -> str | None:
    """Small jobs (tier S) use the small QOS (``cluster.qos_small``); others the device's QOS."""
    if tier == "S":
        return optional_env(cfg.cluster.get("qos_small"))
    return optional_env((cfg.cluster.get(device) or {}).get("qos"))


def array_job(
    cfg,
    tier: str,
    device: str,
    log_dir: Path,
    tasks: list[str] | None = None,
    sksgpu: str | None = None,
    repeats: int | None = None,
    warmup: int | None = None,
    shards: int | None = None,
    run_ids: list[str] | None = None,
) -> Job:
    """A job array running a tier's runs for one device: one task per run in
    ``run_ids`` (what `submit` does), or else ``shards`` tasks splitting the plan.
    ``repeats``/``warmup`` override sizes.yaml (the smoke test runs each once)."""
    sksgpu = sksgpu or sksgpu_command()
    shards = len(run_ids) if run_ids else int(shards or 1)
    run = f"{sksgpu} run --tier {tier} --device {device}"
    extra = "".join(f" --task {shlex.quote(t)}" for t in tasks or [])
    if repeats is not None:
        extra += f" --repeats {int(repeats)}"
    if warmup is not None:
        extra += f" --warmup {int(warmup)}"
    return Job(
        name=f"sksgpu-{tier}-{device}",
        device=device,
        command=(
            f'ids=({" ".join(run_ids)}) && {run} --run-id "${{ids[$SLURM_ARRAY_TASK_ID]}}"{extra}'
            if run_ids
            else f"{run} --shard ${{SLURM_ARRAY_TASK_ID}}/{shards}{extra}"
        ),
        log=str(log_dir / "%x-%A_%a.out"),
        qos=tier_qos(cfg, tier, device) or "",
        array=shards,
    )


def single_job(cfg, kind: str, device: str, command: str, log_dir: Path, tier: str = "S") -> Job:
    """A one-off job (smoke, sim, probe) sized from ``cluster.jobs.<kind>``."""
    spec = (cfg.cluster.get("jobs") or {}).get(kind) or {}
    small = kind in ("smoke", "probe") or tier == "S"
    return Job(
        name=f"sksgpu-{kind}-{tier}" if kind != "probe" else f"sksgpu-probe-{device}",
        device=device,
        command=command,
        log=str(log_dir / "%x-%j.out"),
        cpus=spec.get("cpus_per_task"),
        mem=spec.get("mem"),
        time=spec.get("time"),
        qos=(optional_env(cfg.cluster.get("qos_small")) if small else tier_qos(cfg, tier, device)) or "",
    )


def sbatch(script: Path, dry_run: bool = False, wait: bool = False) -> str | None:
    """Submit a script; returns the job id (None for a dry run)."""
    if dry_run:
        print(f"[dry-run] sbatch {script}")
        return None
    if not shutil.which("sbatch"):
        raise RuntimeError("sbatch not found: run this on a Slurm login node")
    cmd = ["sbatch", "--parsable"] + (["--wait"] if wait else []) + [str(script)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0 and not wait:
        raise RuntimeError(f"sbatch failed: {out.stderr.strip()}")
    job_id = (out.stdout.strip().splitlines() or [""])[0].split(";")[0]
    print(f"submitted {script.name}: job {job_id}")
    return job_id


def write_script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------
# Optional name check (off unless cluster.<device>.name is set)
# ---------------------------------------------------------------------------
def current_cluster() -> str | None:
    """Slurm ClusterName of the node we're on (None if Slurm isn't available)."""
    if not shutil.which("scontrol"):
        return None
    try:
        out = subprocess.run(
            ["scontrol", "show", "config"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if line.strip().startswith("ClusterName"):
            return line.split("=", 1)[1].strip().lower()
    return None


def check_submit_host(cfg, device: str, here: str | None) -> str | None:
    """If ``cluster.<device>.name`` is set and we're on a different cluster, say so."""
    want = ((cfg.cluster.get(device) or {}).get("name") or "").lower()
    if (
        not want
        or here is None
        or here == want
        or optional_env((cfg.cluster.get(device) or {}).get("clusters"))
    ):
        return None
    return (
        f"{device.upper()} jobs run on cluster {want!r}, but this is {here!r}: "
        "submit from there or set `clusters`."
    )


# ---------------------------------------------------------------------------
# Probe: what can the compute nodes see?
# ---------------------------------------------------------------------------
PROBE = r"""
check() {{ if eval "$2" >/dev/null 2>&1; then echo "$1=yes"; else echo "$1=no"; fi; }}
check repo 'test -r {repo}/pyproject.toml'
check env_file 'test -r {env_file}'
check scratch 'mkdir -p "{archive}" && test -w "{archive}"'
check sif_dir 'test -d {sif_dir}'
check beamdata 'test -d {beamdata}'
check apptainer 'command -v apptainer'
check venv '{repo}/.venv/bin/python -c "import sksgpu"'
check uv 'command -v uv || test -x {uv}'
check nvidia_smi 'command -v nvidia-smi && nvidia-smi -L'
echo "hostname=$(hostname)"
echo "cpus=$(nproc)"
echo "gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1)"
# storage.fast as the job itself sees it (it often names a per-job directory
# that only exists inside jobs); the submit-time value if sksgpu can't run here.
fast=$({repo}/.venv/bin/python -c "from sksgpu.config import Config; print(Config.load().storage['fast'])" \
       2>/dev/null || true)
fast=${{fast:-"{fast}"}}
echo "localdir=$fast"
echo "localdir_free_gb=$(df -Pk "$fast" 2>/dev/null | awk 'NR==2{{printf "%.0f", $4/1e6}}')"
echo "memdir_free_gb=$(df -Pk "${{MEMDIR:-/dev/shm}}" 2>/dev/null | awk 'NR==2{{printf "%.0f", $4/1e6}}')"
"""


def probe_path(cfg) -> Path:
    return Path(cfg.storage["archive"]) / "probe" / "probe.json"


def parse_probe(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith(("node:", "#")):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def run_probe(cfg, devices: list[str], out_dir: Path, dry_run: bool = False) -> dict:
    """Submit a tiny job per device (blocking, small QOS) and record what it could see."""
    from .config import dotenv_path

    env_file = cfg.env_file or dotenv_path() or REPO / ".env"
    command = PROBE.format(
        repo=shlex.quote(str(REPO)),
        env_file=shlex.quote(str(env_file)),
        sif_dir=shlex.quote(os.environ.get("SKSGPU_SIF", "/nonexistent")),
        beamdata=shlex.quote(os.environ.get("SKSGPU_BEAMDATA", "/nonexistent")),
        # Inside double quotes in the script, so a variable the site profile
        # leaves for the node (e.g. a per-job local dir) expands there.
        archive=str(cfg.storage.get("archive", "/nonexistent")).replace('"', ""),
        fast=str(cfg.storage.get("fast", "/tmp")).replace('"', ""),
        uv=shlex.quote(shutil.which("uv") or "/nonexistent"),
    )
    procs, logs = {}, {}
    for dev in devices:
        job = single_job(cfg, "probe", dev, command, out_dir)
        job.log = str(out_dir / f"probe-{dev}.out")
        # The probe must not depend on seeing the repo: cd to / instead.
        script = write_script(out_dir / f"probe-{dev}.sbatch", render_job(cfg, job, code_dir=Path("/")))
        logs[dev] = Path(job.log)
        if dry_run:
            sbatch(script, dry_run=True)
            continue
        logs[dev].unlink(missing_ok=True)
        procs[dev] = subprocess.Popen(
            ["sbatch", "--wait", str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        print(f"probe ({dev}) submitted; waiting for it to run...")
    results = {}
    for dev, proc in procs.items():
        proc.wait()
        results[dev] = (
            parse_probe(logs[dev].read_text()) if logs[dev].exists() else {"error": "no output (job failed?)"}
        )
    if results:
        path = probe_path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **results, "repo": str(REPO)}, indent=1))
    return results


# ---------------------------------------------------------------------------
# Code mirror on shared scratch (only if compute nodes can't see this clone)
# ---------------------------------------------------------------------------
def needs_mirror(cfg) -> bool:
    mode = str(cfg.cluster.get("mirror_code", "auto")).lower()
    if mode in ("always", "true", "yes"):
        return True
    if mode in ("never", "false", "no"):
        return False
    path = probe_path(cfg)
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    if data.get("repo") != str(REPO):
        return False  # probe was for another clone; re-run `sksgpu probe`
    return any(isinstance(v, dict) and v.get("repo") == "no" for v in data.values())


def mirror_dir(cfg) -> Path:
    return Path(cfg.storage["archive"]) / "code"


def mirror_code(cfg, dry_run: bool = False) -> tuple[Path, str]:
    """Copy git-tracked files (+ .env, + the uv binary) to scratch.

    Returns the code directory and shell lines that point uv at scratch, so a
    node that can't see $HOME can still `uv run` there.
    """
    dest = mirror_dir(cfg)
    files = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, text=True
    ).stdout.split("\0")
    files = [f for f in files if f]
    env_file = cfg.env_file or (REPO / ".env")
    if not dry_run:
        for rel in files:
            src, dst = REPO / rel, dest / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        if env_file and Path(env_file).exists():
            shutil.copy2(env_file, dest / ".env")
        # The site profile and local overlays travel with the mirror (as
        # config/site.yaml and config/<name>.local.yaml).
        for overlay in getattr(cfg, "overlays", []) or []:
            name = "site.yaml" if overlay == getattr(cfg, "site_file", None) else Path(overlay).name
            (dest / "config").mkdir(parents=True, exist_ok=True)
            shutil.copy2(overlay, dest / "config" / name)
        uv = shutil.which("uv")
        if uv:
            (dest.parent / "bin").mkdir(parents=True, exist_ok=True)
            shutil.copy2(uv, dest.parent / "bin" / "uv")
    base = shlex.quote(str(dest.parent))
    setup = "\n".join(
        [
            f"export PATH={base}/bin:$PATH",
            f"export UV_CACHE_DIR={base}/uv-cache UV_PYTHON_INSTALL_DIR={base}/uv-python",
            f"export SKSGPU_ENV_FILE={shlex.quote(str(dest / '.env'))}",
            "unset SKSGPU_SITE",  # the mirror carries its own copy
            f"(cd {shlex.quote(str(dest))} && uv sync -q)",
        ]
    )
    print(f"code mirrored to {dest} ({len(files)} files)")
    return dest, setup
