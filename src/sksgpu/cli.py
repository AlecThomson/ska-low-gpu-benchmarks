"""Command-line interface: ``sksgpu <command>``.

Typical flow on a Slurm cluster with CPU and GPU nodes::

    sksgpu preflight --tier S              # configs, env vars, containers, beam data, account
    sksgpu trecs fetch                     # once, on a node with internet: the public T-RECS sky
    sksgpu smoke                           # tiny end-to-end run inside an salloc on a GPU node
    sksgpu arrays --tier M                 # telescope models
    sksgpu sky --tier M                    # sky models (T-RECS, or --sky catalogue)
    sksgpu sim --tier M                    # simulate + corrupt + check datasets (GPU job)
    sksgpu submit --tier M                 # sbatch arrays: CPU runs on CPU nodes, GPU runs on GPU nodes
    sksgpu collect --tier M && sksgpu report --tier M
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import Config, ConfigError, as_bool, optional_env, unexpanded_vars

log = logging.getLogger("sksgpu")
REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def archive(cfg: Config) -> Path:
    a = cfg.storage.get("archive", "")
    if unexpanded_vars(a):
        raise ConfigError(f"storage.archive is not set ({a}); export the variables it uses")
    return Path(a)


def results_dir(cfg: Config, tier: str) -> Path:
    r = cfg.storage.get("results") or str(REPO / "results")
    if unexpanded_vars(r):
        r = str(REPO / "results")
    return Path(r) / tier


def sky_dir(cfg: Config) -> Path:
    return archive(cfg) / "skymodels"


def telescope_dir(cfg: Config, variant: str) -> Path:
    return archive(cfg) / "arrays" / f"{variant}.tm"


def dataset_path(cfg: Config, name: str) -> Path:
    return archive(cfg) / "datasets" / f"{name}.ms"


def placeholders(cfg: Config, dataset: str | None, staged: Path | None) -> dict:
    bd = cfg.tools.get("beam_data") or {}
    return {
        "ms": str(staged) if staged else "",
        # The staged copy's directory (local disk or spill), for tools' temporary files;
        # empty (the run's own dir) when reading the archive.
        "temp_dir": str(Path(staged).parent)
        if staged and dataset and Path(staged) != archive(cfg) / "datasets" / f"{dataset}.ms"
        else "",
        "gains_truth": str(archive(cfg) / "datasets" / f"{dataset}.gains.npz") if dataset else "",
        "sky_dir": str(sky_dir(cfg)),
        "feko_dir": bd.get("feko_dir", ""),
        "eep_grid_file": bd.get("eep_grid_file", ""),
        "repo": str(REPO),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_preflight(cfg: Config, args) -> int:
    """Check everything a run needs, without running anything heavy."""
    from .planner import build_plan

    problems, notes = [], []
    try:
        plan = build_plan(cfg, args.tier, device=args.device)
        notes.append(f"plan: {plan.summary()}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"planning failed: {exc}")
        plan = None
    for key in ("archive", "fast", "results"):
        v = cfg.storage.get(key, "")
        if unexpanded_vars(v):
            (notes if key == "results" else problems).append(
                f"storage.{key} = {v}: unset {unexpanded_vars(v)}"
            )
    if args.submit and not optional_env(cfg.cluster.get("account")):
        problems.append("cluster.account is not set: jobs need -A <account> (export SKSGPU_SLURM_ACCOUNT)")
    containers = cfg.tools.get("containers") or {}
    used = {s.container for s in plan.specs if s.container} if plan else set(containers)
    used.add("oskar")
    apptainer = (cfg.tools.get("apptainer") or {}).get("binary", "apptainer")
    if containers and not shutil.which(apptainer):
        from .slurm import module_list

        if any("apptainer" in m or "singularity" in m for m in module_list(cfg.cluster)):
            notes.append(
                f"{apptainer} isn't on PATH here; jobs get it from `module load` ({cfg.cluster['modules']})"
            )
        else:
            problems.append(f"{apptainer} not on PATH (module load apptainer?)")
    devs = ["cpu", "gpu"] if args.device in (None, "all") else [args.device]
    for c in sorted(used):
        entry = containers.get(c)
        sifs = {d: (entry.get(d) if isinstance(entry, dict) else entry) for d in devs}
        for d, sif in sifs.items():
            if sif is None:
                notes.append(f"container {c} ({d}): none (binary from PATH)")
            elif unexpanded_vars(sif):
                problems.append(f"container {c} ({d}): {sif} has unset variables")
            elif not Path(sif).exists():
                problems.append(f"container {c} ({d}): {sif} not found (containers/pull.sh)")
    bd = cfg.tools.get("beam_data") or {}
    beams = {s.params.get("beam") for s in plan.specs} if plan else set()
    for key, needed_for in (("eep_grid_file", "eep-grid"), ("feko_dir", "eep-sph")):
        v = bd.get(key, "")
        needed = needed_for in beams or (plan and any(s.task == "beam" for s in plan.specs))
        if needed and (unexpanded_vars(v) or not Path(v).exists()):
            problems.append(f"beam_data.{key} = {v} missing (needed for {needed_for})")
    src = sky_source(cfg, args)
    faint_on = src == "catalogue" and as_bool((cfg.skymodel.get("faint") or {}).get("enabled"))
    if src == "trecs" or faint_on:
        tdir = (cfg.skymodel.get("trecs") or {}).get("dir", "")
        if unexpanded_vars(tdir) or not Path(tdir).is_dir() or not any(Path(tdir).iterdir()):
            problems.append(f"T-RECS directory {tdir} is missing or empty (run `sksgpu trecs fetch`)")
    if src == "catalogue":
        from .skymodel import catalogue_colnames, check_columns

        cat = cfg.skymodel.get("catalogue", "")
        if unexpanded_vars(cat) or not Path(cat).exists():
            problems.append(f"catalogue {cat} not found (export SKSGPU_CATALOGUE, or use --sky trecs)")
        else:
            try:
                missing = check_columns(cfg.skymodel, catalogue_colnames(cfg.skymodel))
                if missing:
                    problems.append(f"catalogue lacks configured columns: {missing}")
                else:
                    notes.append("catalogue columns: all configured columns present")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"could not read catalogue header: {exc}")
    if args.device in (None, "all", "gpu") and not shutil.which("nvidia-smi"):
        notes.append("nvidia-smi not found here: GPU runs need a GPU node")
    notes.insert(0, f"env file: {cfg.env_file or 'none (using the shell environment)'}")
    for dev in ("cpu", "gpu"):
        part = optional_env((cfg.cluster.get(dev) or {}).get("partition"))
        notes.append(f"slurm {dev} partition: {part or 'cluster default'}")
    from .slurm import needs_mirror, probe_path, venv_python_problem

    vp = venv_python_problem()
    if vp:
        problems.append(vp)

    try:
        if not probe_path(cfg).exists():
            notes.append("run `sksgpu probe` once to check what the CPU/GPU nodes can see")
        elif needs_mirror(cfg):
            notes.append("compute nodes can't see this clone: `submit` will mirror it to storage.archive")
    except (KeyError, TypeError):
        pass
    for n in notes:
        print(f"  note: {n}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    print("preflight:", "OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


def cmd_arrays(cfg: Config, args) -> int:
    from .planner import build_plan
    from .telescope import build_array, write_oskar_telescope

    variants = args.variant or sorted(
        {s.params["array"] for s in build_plan(cfg, args.tier).specs if "array" in s.params}
    )
    feed = (cfg.array.get("station_layout") or {}).get("feed_angles", True)
    for v in variants:
        model = build_array(cfg.array, v)
        out = write_oskar_telescope(model, telescope_dir(cfg, v), feed_angles=feed)
        if (cfg.observation.get("oskar") or {}).get("element_pattern") == "feko_h5":
            from .simulate import link_feko_files

            link_feko_files(Path(cfg.tools["beam_data"]["feko_dir"]), out)
        print(json.dumps(model.summary()))
    return 0


SKY_SOURCES = ("trecs", "catalogue", "synthetic")


def sky_source(cfg: Config, args) -> str:
    """trecs | catalogue | synthetic: `--sky`, `--synthetic-sky`, else skymodel.source."""
    if getattr(args, "synthetic_sky", False):
        return "synthetic"
    src = getattr(args, "sky", None) or str(cfg.skymodel.get("source") or "trecs")
    if src not in SKY_SOURCES:
        raise ConfigError(f"skymodel.source must be one of {', '.join(SKY_SOURCES)}, not {src!r}")
    return src


def trecs_sky(cfg: Config, ra0: float, dec0: float, radius_deg: float):
    """The T-RECS catalogue placed (and tiled) over the field."""
    from . import trecs

    tsky, side, meta = trecs.load(cfg.skymodel.get("trecs") or {})
    return trecs.place(tsky, side, ra0, dec0, radius_deg), meta


def cmd_sky(cfg: Config, args) -> int:
    from .planner import build_plan, required_sky_sizes
    from .skymodel import add_faint, brightest, load_catalogue, select_region, synthetic, write_all

    sc = cfg.skymodel.get("selection") or {}
    pc = cfg.observation["phase_centre"]
    ra0, dec0, radius = pc["ra_deg"], pc["dec_deg"], float(sc.get("radius_deg", 20))
    plan = build_plan(cfg, args.tier)
    sizes = required_sky_sizes(plan)
    # The simulation sky's size: the source budget (small for the smoke tier).
    budget = int(sc.get("max_components_sim", 200000))
    if args.tier == "S":
        # The smoke test simulates exactly the calibration model, so a correct
        # calibration recovers the simulated gains (no unmodelled flux).
        budget = max(sizes or [10])
    src = sky_source(cfg, args)
    if src == "synthetic":
        sky = synthetic(budget, ra0, dec0, radius)
        meta = {"synthetic": True, **sky.stats()}
        sim_sky = sky
    elif src == "trecs":
        sky, meta = trecs_sky(cfg, ra0, dec0, radius)
        sim_sky = sky
    else:
        sky, meta = load_catalogue(cfg.skymodel)
        sky = select_region(sky, ra0, dec0, radius, float(sc.get("min_flux_jy", 0)))
        sim_sky = sky
        faint = cfg.skymodel.get("faint") or {}
        if as_bool(faint.get("enabled")):
            tsky, tmeta = trecs_sky(cfg, ra0, dec0, radius)
            sim_sky, fmeta = add_faint(
                sky,
                tsky,
                budget,
                float(cfg.skymodel.get("ref_freq_hz", 200e6)),
                completeness_jy=faint.get("completeness_jy"),
                floor_jy=faint.get("floor_jy"),
            )
            meta.update(tmeta, **fmeta)
    meta["sky_source"] = src
    sim = brightest(sim_sky, budget)
    out = sky_dir(cfg)
    write_all(sim, out / "sim")
    # Calibration (and predict) models: the brightest N of the catalogue, as in
    # practice; from the merged sky only when the catalogue has too few.
    from_merged = []
    for n in sizes:
        base = sky if len(sky) >= n or sim_sky is sky else sim_sky
        if base is not sky:
            from_merged.append(n)
        write_all(brightest(base, n), out / f"cal_{n}")
    meta.update(n_sim=len(sim), cal_sizes=sizes, cal_sizes_from_merged_sky=from_merged)
    (out / "skymodel_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"sky models ({src}) written to {out}: sim={len(sim)} components, cal sizes={sizes}")
    if "completeness_jy" in meta:
        print(
            f"  faint layer: completeness {meta['completeness_jy']} Jy, floor {meta.get('floor_jy')} Jy, "
            f"{meta.get('faint_added', 0)} T-RECS sources added"
        )
    if len(sim_sky) < max(sizes, default=0):
        print(
            f"  warning: only {len(sim_sky)} components available; "
            "largest cal model is smaller than requested"
        )
    return 0


def cmd_trecs(cfg: Config, args) -> int:
    from . import trecs

    tcfg = cfg.skymodel.get("trecs") or {}
    dest = Path(args.dest or tcfg.get("dir") or "")
    if "${" in str(dest) or not str(dest):
        raise ConfigError("no destination: set SKSGPU_DATA (or skymodel trecs.dir), or pass --dest")
    # --url and $SKSGPU_TRECS_URL first, then trecs.mirrors (default: the CDS and its mirrors).
    env_url = os.environ.get("SKSGPU_TRECS_URL", "")
    mirrors = [*(args.url or []), *env_url.split(), *(tcfg.get("mirrors") or trecs.MIRRORS)]
    if args.action == "prepare":
        trecs.prepare(dest, args.tier or tcfg.get("tier") or "wide", None, tcfg.get("min_flux_mjy"))
        return 0
    trecs.fetch(
        dest,
        mirrors,
        args.files,
        list_only=args.list,
        tier=args.tier or tcfg.get("tier") or "wide",
        min_flux_mjy=tcfg.get("min_flux_mjy"),
        connections=int(args.connections or tcfg.get("connections") or 8),
        use_mirrors=int(args.use_mirrors or tcfg.get("use_mirrors") or 3),
        discover=as_bool(tcfg.get("discover_mirrors", True)),
        hosts=tcfg.get("hosts") or None,
        rank_only=args.action == "mirrors",
    )
    return 0


def _oskar_ini_for(cfg, variant, bandwidth, duration, sky, ms, gpu, beam=None) -> str:
    from .datasets import array_summary, resolve_dataset
    from .simulate import oskar_settings, transit_start_time
    from .telescope import itrf_to_geodetic

    ds = resolve_dataset(cfg, {"array": variant, "bandwidth_hz": bandwidth, "duration_s": duration})
    obs = dict(cfg.observation)
    if beam == "none":
        obs["oskar"] = {**(obs.get("oskar") or {}), "element_pattern": "isotropic"}
    summ_path = telescope_dir(cfg, variant).with_suffix(".stations.json")
    loc = json.loads(summ_path.read_text())["location_itrf_m"] if summ_path.exists() else None
    if loc is None:
        from .telescope import build_array

        loc = build_array(cfg.array, variant).location_itrf_m
    lon = itrf_to_geodetic(loc)[0]
    start = transit_start_time(
        obs["phase_centre"]["ra_deg"], lon, str(obs.get("date", "2027-06-01")), ds.duration_s
    )
    _ = array_summary  # noqa: F841 (kept for clarity: dataset sizes come from the array summary)
    return oskar_settings(obs, ds, telescope_dir(cfg, variant), Path(sky), Path(ms), start, use_gpus=gpu)


def cmd_oskar_ini(cfg: Config, args) -> int:
    variant, bw, dur = args.dataset_params.split(":")
    text = _oskar_ini_for(cfg, variant, float(bw), float(dur), args.sky, args.ms, args.gpu, args.beam)
    Path(args.output).write_text(text)
    return 0


def sim_sky_sha(cfg: Config) -> str | None:
    sky_file = sky_dir(cfg) / "sim.osm"
    return hashlib.sha1(sky_file.read_bytes()).hexdigest()[:12] if sky_file.exists() else None


def dataset_up_to_date(cfg: Config, tier: str, name: str, sky_sha: str | None) -> bool:
    """Whether dataset ``name`` was simulated, checked and corrupted with the current sky
    and the tier's corruption settings (its .done record)."""
    done = dataset_path(cfg, name).with_suffix(".done")
    if not done.exists():
        return False
    rec = json.loads(done.read_text() or "{}")
    noise = (rec.get("corruption") or {}).get("noise_rms_jy")
    corruption = tier_corruption(cfg, tier)
    same_noise = noise is not None and float(noise) == float(corruption.get("noise_rms_jy", 0.0))
    return bool(same_noise and sky_sha is not None and rec.get("sky_sha") == sky_sha)


def datasets_to_simulate(cfg: Config, tier: str, tasks=None, force: bool = False) -> list[str]:
    """The tier's datasets that need simulating, the costliest first (OSKAR's time goes
    as stations x channels x timesteps: the station beams)."""
    from .planner import build_plan

    datasets = build_plan(cfg, tier, tasks=tasks).datasets
    sha = sim_sky_sha(cfg)
    todo = [n for n in datasets if force or not dataset_up_to_date(cfg, tier, n, sha)]
    return sorted(todo, key=lambda n: -datasets[n].n_station * datasets[n].n_chan * datasets[n].n_time)


def cmd_sim(cfg: Config, args) -> int:
    """Simulate, corrupt and check every dataset the tier needs (skips finished ones),
    or only those named with --dataset (one per GPU array task, from `submit`)."""
    from .planner import build_plan
    from .runner import RunContext, RunSpec, execute
    from .simulate import check_ms, corrupt_ms, save_report
    from .telescope import ArrayModel

    plan = build_plan(cfg, args.tier, tasks=args.task)
    rdir = results_dir(cfg, args.tier)
    rdir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(
        cfg=cfg,
        results_file=rdir / "simulate.jsonl",
        log_dir=rdir / "logs" / "sim",
        repeats=1,
        warmup=0,
        dry_run=args.dry_run,
    )
    failures = 0
    corruption = tier_corruption(cfg, args.tier)
    sky_sha = sim_sky_sha(cfg)
    only = set(args.dataset or [])
    unknown = only - set(plan.datasets)
    if unknown:
        log.error("not datasets of tier %s: %s", args.tier, ", ".join(sorted(unknown)))
        return 1
    for name, ds in sorted(plan.datasets.items()):
        if only and name not in only:
            continue
        ms = dataset_path(cfg, name)
        done = ms.with_suffix(".done")
        if not args.force and dataset_up_to_date(cfg, args.tier, name, sky_sha):
            log.info("dataset %s exists", name)
            continue
        if done.exists():
            log.info("dataset %s: its sky or corruption settings changed; simulating it again", name)
        ms.parent.mkdir(parents=True, exist_ok=True)
        if ms.exists():
            shutil.rmtree(ms)
        ini = ms.with_suffix(".ini")
        if not args.dry_run:
            ini.write_text(
                _oskar_ini_for(
                    cfg,
                    ds.variant,
                    ds.bandwidth_hz,
                    ds.duration_s,
                    sky_dir(cfg) / "sim.osm",
                    ms,
                    not args.cpu,
                )
            )
        log.info(
            "simulating %s (%d stations, %d ch, %d t, ~%.2f GB)",
            name,
            ds.n_station,
            ds.n_chan,
            ds.n_time,
            ds.size_bytes(0) / 1e9,
        )
        spec = RunSpec(
            task="simulate",
            tool="oskar",
            device="cpu" if args.cpu else "gpu",
            params={"dataset": name, **ds.params()},
            argv=["oskar_sim_interferometer", str(ini)],
            container="oskar",
            parser="oskar",
            use_gpu=not args.cpu,
        )
        recs = execute(spec, ctx, placeholders(cfg, None, None))
        if args.dry_run:
            continue
        if not recs or recs[-1]["status"] != "ok":
            log.error("OSKAR failed for %s", name)
            failures += 1
            continue
        model = ArrayModel.load_json(telescope_dir(cfg, ds.variant).with_suffix(".stations.json"))
        rep = check_ms(ms, model, ds, fix=True)
        save_report(rep, ms.with_suffix(".check.json"))
        if not rep["ok"]:
            log.error("MS check failed for %s: %s", name, rep["problems"])
            failures += 1
            continue
        info = corrupt_ms(ms, corruption, ms.with_suffix(".gains.npz"))
        log.info("corrupted %s: %s", name, info)
        done.write_text(
            json.dumps(
                {"dataset": ds.params(), "check": rep, "corruption": info, "sky_sha": sky_sha}, default=str
            )
        )
    return 1 if failures else 0


def tier_corruption(cfg: Config, tier: str) -> dict:
    """observation.yaml's corruption, with the tier's own overrides (e.g. no noise for S)."""
    return {**(cfg.observation.get("corruption") or {}), **(cfg.tier(tier).get("corruption") or {})}


def cmd_check_ms(cfg: Config, args) -> int:
    from .simulate import check_ms
    from .telescope import ArrayModel

    model = ArrayModel.load_json(telescope_dir(cfg, args.variant).with_suffix(".stations.json"))
    rep = check_ms(Path(args.ms), model, fix=args.fix)
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep["ok"] else 1


def cmd_plan(cfg: Config, args) -> int:
    from .datasets import human_bytes
    from .planner import build_plan

    plan = build_plan(cfg, args.tier, tasks=args.task, device=args.device)
    print(json.dumps(plan.summary(), indent=1))
    print("\ndatasets:")
    for name, ds in sorted(plan.datasets.items()):
        print(
            f"  {name:32s} stations={ds.n_station:4d} baselines={ds.n_baseline:6d} "
            f"chan={ds.n_chan:5d} x {ds.channel_width_hz / 1e3:.2f} kHz  "
            f"time={ds.n_time:5d} x {ds.integration_s:.3f} s  "
            f"vis={ds.n_vis:.3g}  ~{human_bytes(ds.size_bytes())}"
        )
    if args.list:
        print("\nruns:")
        for s in plan.specs:
            print(f"  {s.run_id} {s.label()}  axes={plan.axes.get(s.run_id)}")
    return 0


def _parse_shard(text: str | None) -> tuple[int, int]:
    if not text:
        return 0, 1
    i, n = text.split("/")
    return int(i), int(n)


def dataset_stamp(cfg: Config, name: str) -> str | None:
    """A short hash of a dataset's .done record (its parameters, checks and
    corruption): it changes whenever the dataset is simulated again."""
    import hashlib

    done = dataset_path(cfg, name).with_suffix(".done")
    try:
        return hashlib.sha1(done.read_bytes()).hexdigest()[:12]
    except OSError:
        return None


def dataset_stamps(cfg: Config, specs) -> dict[str, str | None]:
    """run id -> current stamp of its dataset (runs without a dataset are left out)."""
    cache: dict[str, str | None] = {}
    out = {}
    for s in specs:
        if s.dataset:
            if s.dataset not in cache:
                cache[s.dataset] = dataset_stamp(cfg, s.dataset)
            out[s.run_id] = cache[s.dataset]
    return out


def run_plan(
    cfg: Config,
    tier: str,
    tasks=None,
    device=None,
    shard_text=None,
    repeats=None,
    warmup=None,
    dry_run=False,
    run_ids=None,
) -> list[dict]:
    from .planner import build_plan
    from .runner import RunContext, done_run_ids, execute, group_by_dataset, shard
    from .storage import Stager

    plan = build_plan(cfg, tier, tasks=tasks, device=device)
    sizes = cfg.sizes
    reps = sizes.get("repeats", 3) if repeats is None else repeats
    warm = sizes.get("warmup", 1) if warmup is None else warmup
    idx, count = _parse_shard(shard_text)
    rdir = results_dir(cfg, tier)
    rdir.mkdir(parents=True, exist_ok=True)
    tag = f"{device or 'all'}-{idx}of{count}"
    if run_ids:
        known = {s.run_id for s in plan.specs}
        unknown = [r for r in run_ids if r not in known]
        if unknown:
            raise ConfigError(f"not runs of tier {tier} ({device or 'all'}): {', '.join(unknown)}")
        plan.specs = [s for s in plan.specs if s.run_id in set(run_ids)]
        idx, count = 0, 1
        tag = f"{device or 'all'}-" + "-".join(run_ids)[:60]
    fast = cfg.storage.get("fast", "")
    work = Path(fast) / "runs" if fast and not unexpanded_vars(fast) else None
    ctx = RunContext(
        cfg=cfg,
        results_file=rdir / f"results-{tag}.jsonl",
        log_dir=rdir / "logs",
        work_dir=work,
        repeats=reps,
        warmup=warm,
        dry_run=dry_run,
        timeout_s=(cfg.cluster.get("timeout_s_tiers") or {}).get(tier),
    )
    stamps = dataset_stamps(cfg, plan.specs)
    db = None
    if not dry_run:
        from . import store

        try:  # each record goes straight into the results database (the file is the backup)
            db = store.connect(cfg)
            st = store.states(db, tier, plan.specs, reps, stamps, tier_limit_s(cfg, tier))
            done = {r for r, v in st.items() if v["state"] in (store.DONE, store.FINAL, store.SKIPPED)}
        except Exception as exc:  # noqa: BLE001 - run anyway; `sksgpu import` loads the backup files
            log.warning("results database unavailable (%s); judging what's done from the result files", exc)
            db, done = None, done_run_ids(ctx.results_file, reps, stamps)
    else:
        done = set()
    stager = Stager(cfg.storage, dry_run=dry_run)
    code = git_commit()  # the benchmark code's commit, recorded with every result
    # This attempt: the Slurm task's own job id, or this process outside Slurm.
    attempt = (
        os.environ.get("SLURM_JOB_ID") or f"local-{socket.gethostname()}-{os.getpid()}-{int(time.time())}"
    )
    records = []
    for dataset, specs in group_by_dataset(shard(plan.specs, idx, count)):
        todo = [s for s in specs if s.run_id not in done]
        if not todo:
            continue
        staged = None
        try:
            if dataset:
                staged = stager.stage(dataset, max(s.stage_factor for s in todo))
            # Outputs go where the data went: a dataset that didn't fit on the node's local
            # disk went to the spill directory, and its runs' outputs (images, a written
            # copy of the data) won't fit there either.
            run_ctx = ctx
            if staged is not None and stager.where.get(dataset, (None,))[0] not in (None, "local"):
                run_ctx = dataclasses.replace(ctx, work_dir=Path(staged).parent / "runs")
            for spec in todo:
                on_record = None
                if db is not None:
                    from . import store

                    try:
                        store.started(db, tier, spec.run_id, attempt, host=socket.gethostname())
                    except Exception as exc:  # noqa: BLE001
                        log.warning("couldn't note the attempt in the results database: %s", exc)

                    def on_record(rec, db=db):
                        store.add(db, [rec], tier)

                records += execute(
                    spec,
                    run_ctx,
                    placeholders(cfg, dataset, staged),
                    meta={
                        "axes": plan.axes.get(spec.run_id),
                        "tier": tier,
                        "dataset_stamp": stamps.get(spec.run_id),
                        "code_commit": code,
                        # Where the run's copy of the data was: local disk, or the shared
                        # scratch when it didn't fit (its I/O then went through that).
                        "staged_on": stager.where.get(dataset, (None,))[0] if dataset else None,
                        "attempt": attempt,
                    },
                    on_record=on_record,
                )
        finally:
            if dataset:
                stager.unstage(dataset)
    return records


def cmd_run(cfg: Config, args) -> int:
    recs = run_plan(
        cfg,
        args.tier,
        args.task,
        args.device,
        args.shard,
        args.repeats,
        args.warmup,
        args.dry_run,
        args.run_id,
    )
    failed = [r for r in recs if r["status"] == "failed"]  # a timeout is a result
    print(f"{len(recs)} records, {len(failed)} failed")
    return 1 if failed else 0


def cmd_submit(cfg: Config, args) -> int:
    """Submit jobs from the login node: smoke test, simulation, benchmark arrays, or all of them."""
    from . import slurm

    if not optional_env(cfg.cluster.get("account")):
        print("cluster.account is not set: jobs need -A <account> (set SKSGPU_SLURM_ACCOUNT in .env)")
        return 1
    here = slurm.current_cluster()
    devices = [args.device] if args.device else ["cpu", "gpu"]
    problems = [m for d in devices if (m := slurm.check_submit_host(cfg, d, here))]
    if problems and not args.dry_run:
        print("\n".join(problems))
        return 1
    tier = "S" if args.step == "smoke" else args.tier
    jobs_dir = results_dir(cfg, tier) / "jobs"
    code_dir, env_setup = None, ""
    if slurm.needs_mirror(cfg):
        code_dir, env_setup = slurm.mirror_code(cfg, dry_run=args.dry_run)
    else:
        problem = slurm.venv_python_problem()
        if problem:
            print(f"warning: {problem}")
            if not args.dry_run:
                return 1
    exe = slurm.sksgpu_command(code_dir)
    sky = f" --sky {sky_source(cfg, args)}"
    steps = ["sim", "arrays"] if args.step == "all" else [args.step]
    dependency = f"afterok:{args.after}" if args.after else None
    submitted: list[dict] = []
    resim: list[str] = []  # datasets this submission simulates (again)
    small_time = cfg.cluster.get("time_small") if tier == "S" else None
    tier_time = (cfg.cluster.get("time_tiers") or {}).get(tier)
    tier_res = (cfg.cluster.get("tier_resources") or {}).get(tier) or {}

    def send(job, script_name: str, run_ids: list[str] | None = None) -> str | None:
        """Write and submit one job; remember it (and an array's run ids, one per task)
        for `sksgpu status` and the next `submit`."""
        if small_time and not job.name.startswith("sksgpu-summary"):
            job.time = small_time  # tier S: short jobs reserve little of the QOS's CPU-minutes
        elif tier_time and not job.name.startswith(("sksgpu-prep", "sksgpu-summary")):
            job.time = tier_time  # e.g. tier L: a week, for the benchmark and simulation tasks
        if job.name in (f"sksgpu-{tier}-cpu", f"sksgpu-{tier}-gpu") and tier_res:
            # The same cores and memory for CPU and GPU benchmark tasks (e.g. tier L: 64).
            job.cpus, job.mem = tier_res.get("cpus_per_task", job.cpus), tier_res.get("mem", job.mem)
        script = slurm.write_script(jobs_dir / script_name, slurm.render_job(cfg, job, code_dir, env_setup))
        job_id = slurm.sbatch(script, args.dry_run)
        entry = {"id": job_id, "name": job.name, "array": job.array, "dependency": job.dependency}
        if run_ids:
            entry["run_ids"] = run_ids
        submitted.append(entry)
        return job_id

    if "arrays" in steps or "smoke" in steps:
        # Runs already waiting or running in an earlier array are "queued", not "to run"
        # (run_states), so they aren't queued again; say so, and when that couldn't be checked.
        from .monitor import queued_run_ids

        queued, unread, qerr = queued_run_ids(jobs_dir, "S" if "smoke" in steps else tier)
        if qerr:
            print(
                f"warning: couldn't ask Slurm what is queued ({qerr}): runs still queued may be queued again"
            )
        if unread:
            print(
                f"warning: couldn't read the run ids of arrays {', '.join(unread)}: "
                "their queued runs may be queued again"
            )
        if queued:
            print(f"{len(queued)} runs already queued or running in earlier arrays: left out")

    for step in steps:
        if step == "smoke":
            # The real tiers' path, small: simulate, then CPU and GPU arrays at once
            # (CPU tools on CPU nodes, the targets their images are built for), then
            # one small job that prints the pass/fail table whatever happened.
            cmd = " && ".join([f"{exe} arrays --tier S", f"{exe} sky --tier S{sky}", f"{exe} sim --tier S"])
            job = slurm.single_job(cfg, "sim", "gpu", cmd, jobs_dir, tier="S")
            job.dependency = dependency
            sim_id = send(job, "sksgpu-sim-S.sbatch")
            after_sim = f"afterok:{sim_id or '<sim job id>'}"
            array_ids = []
            resim = datasets_to_simulate(cfg, "S")
            for dev in devices:
                ids = runs_to_do(cfg, "S", dev, args.task, resim=resim, repeats=1)
                if not ids:
                    print(f"S {dev}: every run is done")
                    continue
                job = slurm.array_job(
                    cfg, "S", dev, jobs_dir, tasks=args.task, sksgpu=exe, repeats=1, warmup=0, run_ids=ids
                )
                job.dependency = after_sim
                array_ids.append(send(job, f"sksgpu-S-{dev}.sbatch", ids) or f"<{dev} array id>")
            job = slurm.single_job(cfg, "summary", "cpu", f"{exe} smoke --summary", jobs_dir, tier="S")
            job.dependency = "afterany:" + ":".join(array_ids) if array_ids else after_sim
            send(job, "sksgpu-smoke-summary.sbatch")
            print(f"the pass/fail table: {results_dir(cfg, 'S') / 'smoke.md'} (and the summary job's log)")
        elif step == "sim":
            resim = datasets_to_simulate(cfg, tier)
            # One small CPU job builds the telescope and sky models (quick, idempotent);
            # then each dataset still to simulate gets its own GPU array task, the
            # costliest first, so they run side by side.
            cmd = f"{exe} arrays --tier {tier} && {exe} sky --tier {tier}{sky}"
            job = slurm.single_job(cfg, "prep", "cpu", cmd, jobs_dir, tier=tier)
            job.dependency = dependency
            prep_id = send(job, f"sksgpu-prep-{tier}.sbatch")
            dependency = f"afterok:{prep_id or '<prep job id>'}"
            todo = resim
            if todo:
                names = " ".join(shlex.quote(n) for n in todo)
                pick = '"${names[$SLURM_ARRAY_TASK_ID]}"'
                cmd = f"names=({names}) && {exe} sim --tier {tier} --dataset {pick}"
                job = slurm.single_job(cfg, "sim", "gpu", cmd, jobs_dir, tier=tier)
                job.array, job.log = len(todo), str(jobs_dir / "%x-%A_%a.out")
                job.dependency = dependency
                sim_id = send(job, f"sksgpu-sim-{tier}.sbatch")
                dependency = f"afterok:{sim_id or '<sim job id>'}"
                print(f"simulating {len(todo)} datasets, one GPU task each: {', '.join(todo)}")
            else:
                print("every dataset is simulated already")
        elif step == "arrays":
            for dev in devices:
                ids = runs_to_do(cfg, tier, dev, args.task, resim=resim)
                if not ids:
                    print(f"{tier} {dev}: every run is done")
                    continue
                job = slurm.array_job(cfg, tier, dev, jobs_dir, tasks=args.task, sksgpu=exe, run_ids=ids)
                job.dependency = dependency
                send(job, f"sksgpu-{tier}-{dev}.sbatch", ids)
                print(f"{tier} {dev}: {len(ids)} runs, one task each")
    if not args.dry_run:
        from .monitor import record_submission

        record_submission(jobs_dir, args.step, submitted, git_commit())
    print(f"job scripts and logs: {jobs_dir}")
    print(f"follow it with: sksgpu status --tier {tier} --watch")
    return 0


def tier_repeats(cfg: Config, tier: str) -> int:
    """Repeats per run: the smoke test runs each once."""
    return 1 if tier == "S" else int(cfg.sizes.get("repeats", 3))


def open_db(cfg: Config, tier: str, slurm: bool = True):
    """The results database, with any backup-file lines it lacks loaded and (on the
    login node) Slurm's verdict on attempts that stopped short."""
    from . import store

    db = store.connect(cfg)
    store.import_files(db, results_dir(cfg, tier), tier)
    if slurm:
        store.update_slurm(db, tier)
    return db


def tier_limit_s(cfg: Config, tier: str) -> float:
    """The time a run of this tier is given (cluster.timeout_s, or the tier's own)."""
    cl = cfg.cluster
    return float((cl.get("timeout_s_tiers") or {}).get(tier) or cl.get("timeout_s", 82800))


def run_states(cfg: Config, tier: str, specs, repeats: int | None = None, db=None) -> dict:
    """run id -> {state, reason, attempt, records} for these runs (``store.decide``). A run
    to run (or re-run) whose task in an earlier array Slurm still has pending or running
    is "queued" instead."""
    from . import store
    from .monitor import queued_run_ids

    db = db or open_db(cfg, tier)
    reps = tier_repeats(cfg, tier) if repeats is None else repeats
    st = store.states(db, tier, specs, reps, dataset_stamps(cfg, specs), tier_limit_s(cfg, tier))
    queued, _, _ = queued_run_ids(results_dir(cfg, tier) / "jobs", tier)
    for rid, where in queued.items():
        if rid in st and st[rid]["state"] in (store.TO_RUN, store.RERUN):
            st[rid] = {**st[rid], "state": store.QUEUED, "reason": f"array task {where}"}
    return st


def runs_to_do(cfg: Config, tier: str, device: str, tasks=None, resim=(), repeats=None) -> list[str]:
    """Run ids of a device's plan that need running (one array task each): to run or
    needs re-run in the results database. Runs on datasets about to be simulated
    again (``resim``) are included."""
    from . import store
    from .planner import build_plan

    specs = build_plan(cfg, tier, tasks=tasks, device=device).specs
    st = run_states(cfg, tier, specs, repeats)
    todo = (store.TO_RUN, store.RERUN)
    return [s.run_id for s in specs if st[s.run_id]["state"] in todo or s.dataset in set(resim)]


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or None
    except OSError:
        return None


def cmd_probe(cfg: Config, args) -> int:
    """Check what the CPU and GPU nodes can see (repo, .env, scratch, containers, tools)."""
    from . import slurm

    devices = [args.device] if args.device else ["cpu", "gpu"]
    out_dir = archive(cfg) / "probe"
    results = slurm.run_probe(cfg, devices, out_dir, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    bad = False
    for dev, res in results.items():
        print(
            f"\n{dev.upper()} node ({res.get('hostname', '?')}, {res.get('cpus', '?')} CPUs, "
            f"GPU: {res.get('gpu') or 'none'})"
        )
        for key in (
            "repo",
            "venv",
            "env_file",
            "scratch",
            "sif_dir",
            "beamdata",
            "apptainer",
            "uv",
            "nvidia_smi",
        ):
            val = res.get(key, "?")
            needed = not ((key == "nvidia_smi" and dev == "cpu") or key == "uv")
            mark = "ok" if val == "yes" else ("--" if not needed else "MISSING")
            print(f"  {key:11s} {mark}")
        print(
            f"  local disk ({res.get('localdir', 'storage.fast')}) free: "
            f"{res.get('localdir_free_gb') or '?'} GB   "
            f"$MEMDIR free: {res.get('memdir_free_gb', '?')} GB"
        )
        if res.get("repo") == "no":
            print(
                "  -> this node can't see the repo: `submit` will mirror the code to storage.archive "
                "(mirror_code: auto)"
            )
        hints = {
            "venv": "the venv's Python doesn't run here; `sksgpu preflight` says how to rebuild it",
            "apptainer": "not available after `module load` (check SKSGPU_MODULES in .env)",
            "beamdata": "create $SKSGPU_BEAMDATA with skalow/ (FEKO h5 files) and eep_grid.h5",
            "sif_dir": "fetch the containers into $SKSGPU_SIF (containers/pull.sh)",
        }
        for key, hint in hints.items():
            if res.get(key) == "no":
                print(f"  -> {key}: {hint}")
        if res.get("scratch") != "yes" or res.get("venv") == "no" or "error" in res:
            bad = True
    print(f"\nsaved to {slurm.probe_path(cfg)}")
    return 1 if bad else 0


def cmd_collect(cfg: Config, args) -> int:
    """Gather a tier's outputs in the repo's results/<tier>: the result records, the
    tables (smoke.md, status.md), what was submitted, each run's small output files,
    and the end of every failed run's log. --bundle also packs them in one tarball
    (results, tables and logs only: no datasets, no catalogue)."""
    import tarfile

    from .monitor import failure_text, verdict

    src = results_dir(cfg, args.tier)
    dst = REPO / "results" / args.tier
    dst.mkdir(parents=True, exist_ok=True)
    same = src.resolve() == dst.resolve()
    copied = 0
    if not same:
        for f in [*src.glob("*.jsonl"), *(src / p for p in ("smoke.md", "status.md"))]:
            if f.is_file():
                shutil.copy2(f, dst / f.name)
                copied += 1
    sub = src / "jobs" / "submitted.jsonl"
    if sub.is_file():
        shutil.copy2(sub, dst / "submitted.jsonl")
        copied += 1
    # Each run's kept small outputs (JSON written by the tools, validation inputs).
    runs = dst / "runs"
    for f in (src / "logs").glob("*/*.json"):
        if f.stat().st_size < 10_000_000:
            (runs / f.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, runs / f.parent.name / f.name)
            copied += 1
    status, _, _ = status_text(cfg, args.tier)
    (dst / "status.md").write_text("```\n" + status + "```\n")
    _, latest = current_results(cfg, args.tier)
    bad = [r for r in latest.values() if verdict(r) in ("failed", "invalid")]
    (dst / "failed_runs.txt").write_text("\n\n".join(failure_text(r, 40) for r in bad) + "\n")
    print(f"gathered {copied} files, the status table and {len(bad)} failed-run logs in {dst}")
    if args.bundle:
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        tar = REPO / "results" / f"{args.tier}-{stamp}.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            for f in sorted(dst.rglob("*")):
                if f.is_file() and f.suffix in (".jsonl", ".json", ".md", ".txt", ".csv", ".png", ".html"):
                    t.add(f, arcname=f"{args.tier}/{f.relative_to(dst)}")
        print(f"bundle: {tar} ({tar.stat().st_size / 1e6:.1f} MB)")
    return 0


def cmd_report(cfg: Config, args) -> int:
    from . import store
    from .analysis.report import write_report
    from .planner import build_plan

    out_dir = Path(args.output) if args.output else REPO / "results" / args.tier
    if args.results:  # a results directory given: its files, as they are
        out = write_report(cfg, args.tier, Path(args.results), out_dir, include_invalid=args.include_invalid)
    else:
        # From the database: the done runs' measurements (their deciding attempt), and
        # the runs not done, with their state and reason.
        specs = build_plan(cfg, args.tier).specs
        st = run_states(cfg, args.tier, specs)
        done = [r for v in st.values() if v["state"] == store.DONE for r in v["records"]]
        done = [r for r in done if r.get("status") != store.STARTED]
        lbl = {s.run_id: s.label() for s in specs}
        pending = [
            {"run_id": rid, "run": lbl[rid], "state": v["state"], "reason": v["reason"]}
            for rid, v in st.items()
            if v["state"] != store.DONE
        ]
        out = write_report(
            cfg,
            args.tier,
            results_dir(cfg, args.tier),
            out_dir,
            include_invalid=args.include_invalid,
            records=done,
            not_done=pending,
        )
    print(f"report written to {out.parent}:")
    print(f"  {out.name:24s} the report (Markdown)")
    print(f"  {'dashboard.html':24s} the shareable page: one self-contained file (charts need internet)")
    csvs = sorted(p.name for p in out.parent.glob("*.csv"))
    if csvs:
        print(f"  {'*.csv':24s} the tables: {', '.join(csvs)}")
    if (out.parent / "plots").is_dir():
        print(f"  {'plots/':24s} the report's plots")
    return 0


def cpu_target_mismatch(cfg: Config) -> str | None:
    """Why this node can't run the cpu images, or None. They're built for one CPU
    (e.g. -march=znver3, AMD Zen 3) and die with SIGILL on another vendor's CPU."""
    from .runner import build_info

    march = str((build_info(cfg.tools, "astron", "cpu") or {}).get("march", ""))
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return None
    vendor = next((ln.split(":", 1)[1].strip() for ln in cpuinfo if ln.startswith("vendor_id")), "")
    amd = march.startswith("znver")
    intel = bool(march) and not amd and not march.startswith("x86-64")
    if (amd and vendor == "GenuineIntel") or (intel and vendor == "AuthenticAMD"):
        return f"the cpu images are built for -march={march}, and this node's CPU is {vendor}"
    return None


def current_results(cfg: Config, tier: str, specs=None):
    """The tier's plan (or ``specs``, already planned), and the newest result of each
    planned run on current data."""
    from . import store
    from .monitor import latest_results
    from .planner import build_plan

    specs = build_plan(cfg, tier).specs if specs is None else specs
    recs = store.records(open_db(cfg, tier, slurm=False), tier)
    return specs, latest_results(specs, dataset_stamps(cfg, specs), recs)


def results_table(cfg: Config, tier: str = "S") -> tuple[str, int]:
    """The pass/fail table of the latest result of every run in the tier's current plan
    (older records, and runs no longer in the plan, are left out). Returns (text, bad)."""
    specs, latest = current_results(cfg, tier)
    rows = sorted(
        latest.values(),
        key=lambda r: (r["task"], r["tool"], r["device"], str((r.get("params") or {}).get("dataset"))),
    )
    lines = [
        f"  {'task':16s} {'tool':22s} {'dev':4s} {'status':7s} {'valid':6s} wall_s  {'dataset':26s} params"
    ]
    bad = 0
    for r in rows:
        valid = r.get("valid")
        bad += not (r["status"] == "ok" and valid is not False)
        p = r["params"]
        # The dataset names the array, channels and timesteps (e.g. aa2_sub18_s_ch288_t141).
        dataset = p.get("dataset") or p.get("array") or "-"
        short = ",".join(f"{k}={p[k]}" for k in ("n_src", "beam", "image_size") if k in p)
        lines.append(
            f"  {r['task']:16s} {r['tool']:22s} {r['device']:4s} {r['status']:7s} "
            f"{str(valid):6s} {r['wall_s']:6.1f}  {dataset:26s} {short}"
        )
    missing = len(specs) - len(rows)
    lines.append(
        f"\n{len(rows)} runs, {bad} failed or invalid"
        + (f", {missing} not run" if missing else "")
        + f". Logs: {results_dir(cfg, tier) / 'logs'}"
    )
    return "\n".join(lines), bad + missing


smoke_table = results_table  # the smoke test's table is the tier-S results table


def status_text(
    cfg: Config,
    tier: str,
    job_ids: list[str] | None = None,
    plans: dict | None = None,
    interval: int | None = None,
) -> tuple[str, bool, str | None]:
    """The `sksgpu status` screen; whether any job may still be active; and Slurm's error,
    if it didn't answer. Only what can be seen: job and array task states, what each
    running task is on (from its log), and the runs' results. ``plans`` caches the plan
    across refreshes of a watch."""
    from .monitor import (
        ACTIVE,
        fmt_duration,
        job_summary,
        now_running,
        slurm_jobs,
        submissions,
        tally,
    )
    from .planner import build_plan

    plans = {} if plans is None else plans
    jobs_dir = results_dir(cfg, tier) / "jobs"
    # The latest submission's jobs, and any from earlier submissions still queued or
    # running (e.g. a CPU array still waiting after a GPU-only resubmission).
    subs = submissions(jobs_dir)
    sub = subs[-1] if subs else {}
    if job_ids:
        jobs, earlier = [{"id": i, "name": "", "array": None} for i in job_ids], []
    else:
        jobs = list(sub.get("jobs") or [])
        seen = {str(j["id"]) for j in jobs}
        earlier = [j for s in subs[:-1] for j in s.get("jobs") or [] if str(j["id"]) not in seen]
    acct, reasons, slurm_error = slurm_jobs([str(j["id"]) for j in jobs + earlier])
    if not slurm_error:
        # An earlier job counts only while Slurm shows it active; with no answer from
        # Slurm there's no telling, so they're left out rather than shown as unknown.
        queued = {k.split("_")[0] for k in reasons}
        live = [
            j
            for j in earlier
            if str(j["id"]) in queued or any(r["state"] in ACTIVE for r in acct.get(str(j["id"]), []))
        ]
        jobs = [j for j in earlier if j in live] + jobs
    head = f"tier {tier}  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    out = [head + (f"  (refreshing every {interval} s; Ctrl-C to stop)" if interval else "")]
    if "all" not in plans:
        plans["all"] = build_plan(cfg, tier).specs
    specs, latest = current_results(cfg, tier, plans["all"])
    active, task_lines = False, []
    if slurm_error:
        out.append(f"\nSlurm didn't answer: {slurm_error}")
    if jobs:
        when = f" (latest submitted {sub['time'][:16].replace('T', ' ')} UTC)" if sub and not job_ids else ""
        out.append(f"\nSlurm jobs{when}:")
        for j in jobs:
            jid = str(j["id"])
            rows = acct.get(jid, [])
            name = j.get("name") or (rows[0]["name"] if rows else "")
            line, is_active = job_summary(rows, reasons, jid)
            active |= is_active
            out.append(f"  {jid:>10s}  {name:24s} {line}")
            # Array tasks (one per run) and single jobs: only what's running now.
            for r in rows:
                if r["state"] == "RUNNING":
                    now = now_running(jobs_dir, jid, r["task"])
                    if now:
                        task = f"_{r['task']}" if r["task"] else ""
                        task_lines.append(f"  {name}{task}: {now[0]} ({fmt_duration(now[1])})")
    else:
        out.append("\nno submission recorded here (pass --jobs ID,ID to follow jobs by id)")
    if task_lines:
        out.append("\nnow running:")
        out += task_lines
    counts = tally(specs, latest, rerun=active)
    cols = ["valid", "ran", "timeout", "invalid", "failed", "re-run", "to run"] if active else [
        "valid", "ran", "timeout", "invalid", "failed", "to run"]  # fmt: skip
    out.append(f"\nruns ({len(specs)} planned):")
    out.append(f"  {'task':16s} {'dev':4s} " + " ".join(f"{c:>7s}" for c in cols))
    for (task, dev), c in sorted(counts.items()):
        out.append(f"  {task:16s} {dev:4s} " + " ".join(f"{c[k]:7d}" for k in cols))
    from . import store

    st = run_states(cfg, tier, specs)
    rerun = [(rid, v) for rid, v in st.items() if v["state"] == store.RERUN]
    if rerun:
        lbl = {sp.run_id: sp.label() for sp in specs}
        out.append(f"\nneeds re-run ({len(rerun)}; `sksgpu runs --tier {tier}` for every run's state):")
        for rid, v in rerun[:12]:
            out.append(f"  {rid}  {lbl[rid]}  {v['reason']}")
        if len(rerun) > 12:
            out.append(f"  ... {len(rerun) - 12} more")
    # Done, but on shared scratch only because the node's local disk was full: their I/O
    # isn't comparable with the same run on local disk elsewhere.
    fell = [
        rid
        for rid, v in st.items()
        if v["state"] == store.DONE and any(r.get("staged_on") == "scratch-fallback" for r in v["records"])
    ]
    if fell:
        lbl = {sp.run_id: sp.label() for sp in specs}
        out.append(
            f"\non shared scratch because the node's local disk was full ({len(fell)}; to repeat them on"
            f" local disk: `sksgpu mark --tier {tier} --rerun ID...`):"
        )
        out += [f"  {rid}  {lbl[rid]}" for rid in fell[:12]]
        if len(fell) > 12:
            out.append(f"  ... {len(fell) - 12} more")
    return "\n".join(out) + "\n", active, slurm_error


def cmd_status(cfg: Config, args) -> int:
    """Where a tier's jobs and runs stand. With --watch, refresh until every job is
    known to be finished: through Slurm outages (shown, and not taken as finished) and
    errors in a refresh (shown with the last good screen); Ctrl-C stops it."""
    ids = [i for i in (args.jobs or "").replace(" ", ",").split(",") if i] or None
    interval = max(10, int(args.watch)) if args.watch else None
    plans: dict = {}
    text, last_answer = "", None
    try:
        while True:
            try:
                text, active, slurm_error = status_text(cfg, args.tier, ids, plans, interval)
                if not slurm_error:
                    last_answer = datetime.now()
                elif last_answer:
                    text += f"(Slurm last answered at {last_answer.strftime('%H:%M:%S')})\n"
                screen = text
            except Exception as exc:  # noqa: BLE001 - a watch outlasts a bad refresh
                if not interval:
                    raise
                active = True
                when = datetime.now().strftime("%H:%M:%S")
                screen = text + f"\nrefresh failed at {when}: {exc!r}; trying again in {interval} s\n"
            if interval:
                print("\033[H\033[2J", end="")
            print(screen, flush=True)
            if not interval or not active:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nstopped watching")
    if text:
        with contextlib.suppress(OSError):
            (results_dir(cfg, args.tier) / "status.md").write_text("```\n" + text + "```\n")
    return 0


def cmd_runs(cfg: Config, args) -> int:
    """Every planned run's state and the reason for it, from the results database."""
    from .planner import build_plan

    specs = build_plan(cfg, args.tier, device=args.device).specs
    st = run_states(cfg, args.tier, specs)

    def norm(state: str) -> str:  # "needs-re-run", "needs re-run" and "needs re run" alike
        return state.replace(" ", "-").lower()

    want = norm(args.state or "")
    rows = [(s, st[s.run_id]) for s in specs if not want or norm(st[s.run_id]["state"]) == want]
    for s, v in rows:
        print(f"  {s.run_id}  {v['state']:13s} {s.label()}  {v['reason']}")
    counts: dict[str, int] = {}
    for v in st.values():
        counts[v["state"]] = counts.get(v["state"], 0) + 1
    print(f"\n{len(rows)} shown; " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    return 0


def cmd_mark(cfg: Config, args) -> int:
    """Record a decision on runs: re-run them, skip them, or clear an earlier mark."""
    from . import store
    from .planner import build_plan

    specs = build_plan(cfg, args.tier).specs
    known = {s.run_id for s in specs}
    run_ids = list(args.run_ids)
    if args.container:  # every run in this container image (e.g. after a fix to how it runs)
        run_ids += [s.run_id for s in specs if s.container == args.container and s.run_id not in run_ids]
    if not run_ids:
        print("no runs given: name run ids, or --container")
        return 1
    unknown = [r for r in run_ids if r not in known]
    if unknown:
        print(f"not runs of tier {args.tier}: {', '.join(unknown)}")
        return 1
    action = "rerun" if args.rerun else ("skip" if args.skip else "clear")
    store.mark(store.connect(cfg), args.tier, run_ids, action, args.reason or "")
    print(f"marked {len(run_ids)} runs: {action}" + (f" ({args.reason})" if args.reason else ""))
    return 0


def cmd_import(cfg: Config, args) -> int:
    """Load result-file lines the database doesn't have (results from before the
    database, or writes that failed)."""
    from . import store

    db = store.connect(cfg)
    n = store.import_files(db, results_dir(cfg, args.tier), args.tier)
    print(f"{n} new records loaded into {store.ledger_path(cfg)}")
    return 0


def cmd_reparse(cfg: Config, args) -> int:
    """Read stage times again from the kept run logs into the results database (after
    a parser fix); nothing runs again."""
    from . import parsers, store
    from .planner import build_plan

    parser_of = {s.run_id: s.parser for s in build_plan(cfg, args.tier).specs}
    n, stale = store.reparse(store.connect(cfg), args.tier, parser_of, parsers.parse)
    print(
        f"{n} records updated"
        + (f"; {stale} skipped (log gone or rewritten by a later attempt)" if stale else "")
    )
    return 0


def cmd_results(cfg: Config, args) -> int:
    """Every planned run's latest result: one line each, with its dataset and wall time."""
    text, _ = results_table(cfg, args.tier)
    print(text)
    return 0


def cmd_logs(cfg: Config, args) -> int:
    """The end of each failed or invalid run's log (or the given runs'), cleaned up."""
    from .monitor import failure_text, verdict

    specs, latest = current_results(cfg, args.tier)
    if args.run_ids:
        recs = [latest[r] for r in args.run_ids if r in latest]
        missing = [r for r in args.run_ids if r not in latest]
        if missing:
            print(f"no current result for: {', '.join(missing)}")
    else:
        recs = sorted(
            (r for r in latest.values() if verdict(r) in ("failed", "invalid", "timeout")),
            key=lambda r: (r["task"], r["tool"], r["device"]),
        )
    if not recs:
        print("no failed, invalid or timed-out runs")
    for r in recs:
        print(failure_text(r, args.lines) + "\n")
    return 0


def cmd_smoke(cfg: Config, args) -> int:
    """Tiny end-to-end run of everything on tier S, with a pass/fail matrix.

    Run in an interactive allocation this does everything in turn; `submit --step
    smoke` runs the same as job arrays and calls `smoke --summary` for the table."""
    tier = "S"
    steps = []

    def step(name, fn):
        try:
            rc = fn()
        except Exception as exc:  # noqa: BLE001
            log.exception("smoke step %s failed", name)
            rc = f"error: {exc}"
        steps.append((name, rc))
        return rc

    if not getattr(args, "summary", False):
        device = args.device
        why = cpu_target_mismatch(cfg) if device in (None, "all", "cpu") else None
        if why:
            print(
                f"warning: skipping the CPU runs here: {why}. "
                "`sksgpu submit --step smoke` runs them on CPU nodes."
            )
            device = "gpu"
        src = sky_source(cfg, args)
        pre = argparse.Namespace(tier=tier, device=device, sky=src, submit=False)
        step("preflight", lambda: cmd_preflight(cfg, pre))
        if not args.skip_sim:
            step("arrays", lambda: cmd_arrays(cfg, argparse.Namespace(tier=tier, variant=None)))
            step("sky", lambda: cmd_sky(cfg, argparse.Namespace(tier=tier, sky=src)))
            no_gpu = device == "cpu"
            step(
                "sim",
                lambda: cmd_sim(
                    cfg, argparse.Namespace(tier=tier, task=None, dry_run=False, force=args.force, cpu=no_gpu)
                ),
            )
        step("run", lambda: (run_plan(cfg, tier, device=device, repeats=1, warmup=0), 0)[1])
    step("report", lambda: cmd_report(cfg, argparse.Namespace(tier=tier, results=None, output=None)))

    table, bad = results_table(cfg, tier)
    text = "=== smoke test ===\n" + "".join(f"  {n:10s} {'ok' if rc == 0 else rc}\n" for n, rc in steps)
    text += "\n" + table + "\n"
    print("\n" + text)
    with contextlib.suppress(OSError):
        (results_dir(cfg, tier) / "smoke.md").write_text("```\n" + text + "```\n")
    return 0 if bad == 0 and all(rc == 0 for _, rc in steps) else 1


# ---------------------------------------------------------------------------
def add_sky_args(sp) -> None:
    sp.add_argument(
        "--sky",
        choices=SKY_SOURCES,
        help="simulated sky: trecs (public), catalogue (+ T-RECS faint layer if enabled), "
        "or synthetic (random); default: skymodel.source",
    )
    sp.add_argument("--synthetic-sky", action="store_true", help="same as --sky synthetic")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sksgpu", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, help="config directory (default: ./config or $SKSGPU_CONFIG)")
    p.add_argument("--env-file", type=Path, help="env file (default: ./.env or $SKSGPU_ENV_FILE)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def tiered(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--tier", default="S")
        sp.set_defaults(func=fn)
        return sp

    sp = tiered("preflight", cmd_preflight, "check configs, env, containers, beam data, catalogue header")
    sp.add_argument("--device", choices=["cpu", "gpu", "all"])
    add_sky_args(sp)
    sp.add_argument("--submit", action="store_true", help="also check what `submit` needs")

    sp = tiered("arrays", cmd_arrays, "write OSKAR telescope models")
    sp.add_argument("--variant", action="append")

    sp = tiered("sky", cmd_sky, "build sky models (T-RECS, catalogue, or synthetic)")
    add_sky_args(sp)

    sp = sub.add_parser(
        "trecs", help="download the public T-RECS catalogues (CDS); run on a node with internet"
    )
    sp.add_argument(
        "action",
        choices=["fetch", "prepare", "mirrors"],
        help="fetch: download a tier (then prepare it); prepare: compact the downloaded tier again; "
        "mirrors: list the mirrors that serve it, fastest first, without downloading",
    )
    sp.add_argument("--tier", choices=["deep", "medium", "wide"], help="default: trecs.tier (wide)")
    sp.add_argument("--dest", help="directory (default: skymodel trecs.dir)")
    sp.add_argument("--connections", type=int, help="transfers per mirror (default: trecs.connections, 8)")
    sp.add_argument(
        "--use-mirrors", type=int, help="mirrors to download from at once (default: trecs.use_mirrors, 3)"
    )
    sp.add_argument(
        "--files", nargs="+", help="file names or glob patterns (default: the AGN and SFG catalogues)"
    )
    sp.add_argument(
        "--url",
        action="append",
        help="a mirror's base URL, or a local directory with the files; tried before trecs.mirrors "
        "(repeatable)",
    )
    sp.add_argument("--list", action="store_true", help="only list the files and their columns")
    sp.set_defaults(func=cmd_trecs)

    sp = tiered("sim", cmd_sim, "simulate, corrupt and check datasets")
    sp.add_argument("--task", action="append")
    sp.add_argument("--cpu", action="store_true", help="simulate on the CPU")
    sp.add_argument("--dataset", action="append", help="only this dataset (repeatable)")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--dry-run", action="store_true")

    sp = sub.add_parser("oskar-ini", help="(internal) write an OSKAR settings file")
    sp.add_argument("--dataset-params", required=True, help="variant:bandwidth_hz:duration_s")
    sp.add_argument("--sky", required=True)
    sp.add_argument("--ms", required=True)
    sp.add_argument("--beam", default="analytic")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--gpu", dest="gpu", action="store_true", default=True)
    g.add_argument("--cpu", dest="gpu", action="store_false")
    sp.add_argument("-o", "--output", required=True)
    sp.set_defaults(func=cmd_oskar_ini)

    sp = sub.add_parser("check-ms", help="check (and --fix) a simulated MS")
    sp.add_argument("ms")
    sp.add_argument("--variant", required=True)
    sp.add_argument("--fix", action="store_true")
    sp.set_defaults(func=cmd_check_ms)

    sp = tiered("plan", cmd_plan, "show the runs and datasets for a tier")
    sp.add_argument("--task", action="append")
    sp.add_argument("--device", choices=["cpu", "gpu", "all"])
    sp.add_argument("--list", action="store_true")

    sp = tiered("run", cmd_run, "execute runs here (inside a job or salloc)")
    sp.add_argument("--task", action="append")
    sp.add_argument("--device", choices=["cpu", "gpu", "all"])
    sp.add_argument("--shard", help="i/N: runs i, i+N, ... of the plan")
    sp.add_argument("--run-id", action="append", help="only this run (repeatable)")
    sp.add_argument("--repeats", type=int)
    sp.add_argument("--warmup", type=int)
    sp.add_argument("--dry-run", action="store_true")

    sp = tiered("submit", cmd_submit, "submit jobs from the login node (smoke | sim | arrays | all)")
    sp.add_argument(
        "--step",
        choices=["arrays", "smoke", "sim", "all"],
        default="arrays",
        help="arrays: benchmark job arrays (default); smoke: the smoke test as one GPU job; "
        "sim: telescope/sky models (a CPU job), then one GPU array task per dataset to simulate; "
        "all: sim, then the arrays",
    )
    sp.add_argument("--task", action="append")
    sp.add_argument("--device", choices=["cpu", "gpu"], help="only this device's array")
    add_sky_args(sp)
    sp.add_argument("--after", help="job id the first submitted job should wait for (afterok)")
    sp.add_argument("--dry-run", action="store_true")

    sp = sub.add_parser("probe", help="check what the CPU and GPU nodes can see (submits tiny jobs, waits)")
    sp.add_argument("--device", choices=["cpu", "gpu"])
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_probe)

    sp = tiered("collect", cmd_collect, "gather a tier's results, tables and failure logs in the repo")
    sp.add_argument("--bundle", action="store_true", help="also pack them in results/<tier>-<date>.tar.gz")

    sp = tiered("status", cmd_status, "where a tier's jobs and runs stand")
    sp.add_argument(
        "--watch", nargs="?", const=60, type=int, metavar="SECONDS",
        help="refresh every SECONDS (default 60, at least 10) until every job is finished",
    )  # fmt: skip
    sp.add_argument("--jobs", help="follow these job ids (comma-separated) instead of the last submission")

    tiered("results", cmd_results, "every run's latest result: dataset, status, wall time")

    sp = tiered("runs", cmd_runs, "every run's state (done, needs re-run, ...) and why")
    sp.add_argument("--state", help="only runs in this state (e.g. needs-re-run, to-run, final)")
    sp.add_argument("--device", choices=["cpu", "gpu"])

    sp = tiered("mark", cmd_mark, "record a decision on runs: re-run, skip, or clear")
    sp.add_argument("run_ids", nargs="*")
    sp.add_argument("--container", help="also every run in this container image (e.g. astron)")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--rerun", action="store_true")
    g.add_argument("--skip", action="store_true")
    g.add_argument("--clear", action="store_true")
    sp.add_argument("--reason", default="")

    tiered("import", cmd_import, "load result files the results database doesn't have yet")
    tiered("reparse", cmd_reparse, "read stage times again from the kept run logs (after a parser fix)")

    sp = tiered("logs", cmd_logs, "the end of each failed or invalid run's log")
    sp.add_argument("run_ids", nargs="*", help="these runs instead (any status)")
    sp.add_argument("-n", "--lines", type=int, default=20, help="lines of each log (default 20)")

    sp = tiered("report", cmd_report, "aggregate, fit, project and write the report")
    sp.add_argument("--results", help="results directory (default: storage.results/<tier>)")
    sp.add_argument("--output")
    sp.add_argument("--include-invalid", action="store_true", help="also use runs failing a gate (debug)")

    sp = sub.add_parser("smoke", help="tiny end-to-end run (tier S) with a pass/fail matrix")
    sp.add_argument("--device", choices=["cpu", "gpu", "all"], default="all")
    add_sky_args(sp)
    sp.add_argument("--skip-sim", action="store_true")
    sp.add_argument("--force", action="store_true", help="re-simulate even if datasets exist")
    sp.add_argument(
        "--summary", action="store_true", help="only print the pass/fail table of the runs already done"
    )
    sp.set_defaults(func=cmd_smoke, tier="S")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = Config.load(args.config, args.env_file)
        return int(args.func(cfg, args) or 0)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
