"""Load JSONL run records into tidy tables.

``runs``: one row per measured repeat. ``points``: one row per run id (median
over repeats), with the parametric axes as columns, a work measure and a
throughput, so every result can be shown against baselines, sources, channels,
image size, ... rather than as a bare number.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AXIS_COLUMNS = {
    # sweep axis -> the numeric column it is plotted against
    "array": "n_baseline",
    "bandwidth_hz": "n_chan",
    "duration_s": "n_time",
    "n_src": "n_src",
    "image_size": "image_size",
    "pixel_scale_arcsec": "pixel_scale_arcsec",
    "epsilon": "epsilon",
    "n_dir": "n_dir",
    "beam": "beam",
}

BEAM_SHORT = {"ska-low-analytic": "analytic", "ska-low-eep-grid": "eep-grid", "ska-low-eep-sph": "eep-sph"}


def load_records(results_dir: Path) -> list[dict]:
    recs = []
    for f in sorted(Path(results_dir).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except ValueError:
                continue
    return recs


def expand_beam_records(rec: dict) -> list[dict]:
    """Turn one ska_benchmark.py record into per-(tool, device, model, kind) rows."""
    js = rec.get("json") or {}
    rows = []

    def add(tool, device, key, entry, threads):
        if not entry or entry.get("median") is None:
            return
        kind, model = key.split("/", 1)
        rows.append(
            {
                **{
                    k: rec[k]
                    for k in (
                        "run_id",
                        "status",
                        "valid",
                        "host",
                        "build",
                        "versions",
                        "allocated_cpus",
                        "allocated_gpus",
                        "code_commit",
                        "attempt",
                    )
                    if k in rec
                },  # fmt: skip
                "task": f"beam_{kind}",
                "tool": tool,
                "device": device,
                "variant": rec.get("variant", "release"),
                "params": {
                    **rec.get("params", {}),
                    "beam": BEAM_SHORT.get(model, model),
                    "n_dir": entry.get("n"),
                },
                "axes": ["n_dir", "beam"],
                "warmup": False,
                "wall_s": entry["median"],
                "first_s": entry.get("first"),
                "threads": threads,
                "beam_json": True,
            }
        )

    # The CPU run supplies CPU/EveryBeam rows, the GPU run the GPU rows.
    if rec.get("device") == "cpu":
        for key, e in (js.get("hyperbeam_cpu_all") or {}).items():
            add("hyperbeam", "cpu", key, e, rec.get("threads", "all"))
        for key, e in (js.get("hyperbeam_cpu_1") or {}).items():
            add("hyperbeam-1thread", "cpu", key, e, 1)
        for key, e in (js.get("everybeam") or {}).items():
            if "/" in key:
                add("everybeam-1thread", "cpu", key, e, 1)
    else:
        for key, e in ((js.get("hyperbeam_gpu") or {}).get("results") or {}).items():
            add("hyperbeam", "gpu", key, e, None)
    return rows


def runs_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        if r.get("task") == "beam" and r.get("json"):
            rows += expand_beam_records(r)
            continue
        rows.append(r)
    flat = []
    for r in rows:
        d = {
            k: v
            for k, v in r.items()
            if k not in ("params", "internal", "gpu", "host", "versions", "build", "json", "validation")
        }
        for k, v in (r.get("params") or {}).items():
            d[k] = v
        for k, v in (r.get("internal") or {}).items():
            d[f"int_{k}"] = v
        g = r.get("gpu") or {}
        d["gpu_energy_j"] = g.get("energy_j")
        d["gpu_util_mean_pct"] = g.get("util_mean_pct")
        h = r.get("host") or {}
        d["cpu_model"] = h.get("cpu_model")
        d["gpu_model"] = ",".join(x.get("name", "") for x in h.get("gpus") or []) or None
        d["hostname"] = h.get("hostname")
        d["axes"] = tuple(r.get("axes") or ())
        flat.append(d)
    df = pd.DataFrame(flat)
    if df.empty:
        return df
    if "warmup" in df:
        df = df[~df["warmup"].fillna(False).astype(bool)]
    return df.reset_index(drop=True)


def work_measure(row: pd.Series) -> float:
    """A task's natural unit of work, for throughput (work / s)."""
    t = row.get("task")
    n_vis = row.get("n_vis")
    if t in ("calibrate", "predict"):
        return float(n_vis) * float(row.get("n_src", 1) or 1)
    if t in ("gridding", "degridding", "gridding_aterm", "kernel", "io", "simulate"):
        return float(n_vis) if n_vis == n_vis and n_vis is not None else np.nan
    if str(t).startswith("beam"):
        return float(row.get("n_dir") or np.nan)
    return np.nan


WORK_UNITS = {
    "calibrate": "vis x components",
    "predict": "vis x components",
    "gridding": "vis",
    "degridding": "vis",
    "gridding_aterm": "vis",
    "kernel": "vis",
    "io": "vis",
    "simulate": "vis",
    "beam_element": "directions",
    "beam_station": "directions",
}

GROUP_KEYS = ["task", "tool", "device", "variant"]


def points_frame(runs: pd.DataFrame, include_invalid: bool = False) -> pd.DataFrame:
    """Median over repeats per run id, with work and throughput.

    Runs that failed a correctness gate are left out (a timing only counts if the
    output is right) unless ``include_invalid``.
    """
    if runs.empty:
        return runs
    ok = runs[runs["status"] == "ok"].copy()
    if not include_invalid and "valid" in ok:
        bad = set(ok.loc[ok["valid"].apply(lambda v: v is False), "run_id"])
        ok = ok[~ok["run_id"].isin(bad)]
    if ok.empty:
        return ok
    keep_first = [c for c in ok.columns if c not in ("wall_s", "repeat", "timestamp", "log", "cmd")]
    g = ok.groupby(["run_id", "task", "tool", "device", "variant"], dropna=False)
    med = g["wall_s"].median().rename("wall_s")
    q1 = g["wall_s"].quantile(0.25).rename("wall_q1")
    q3 = g["wall_s"].quantile(0.75).rename("wall_q3")
    n = g["wall_s"].count().rename("n_repeats")
    first = (
        g[keep_first].first().drop(columns=["run_id", "task", "tool", "device", "variant"], errors="ignore")
    )
    pts = pd.concat([med, q1, q3, n, first], axis=1).reset_index()
    pts["work"] = pts.apply(work_measure, axis=1)
    pts["throughput"] = pts["work"] / pts["wall_s"]
    if "valid" in pts:
        pts["valid"] = pts["valid"].astype("object")
    return pts


def add_allocation(points: pd.DataFrame) -> pd.DataFrame:
    """What each point was allocated and used, with no price attached: ``cores`` and
    ``gpus`` (from the job), and ``core_hours`` / ``gpu_hours`` (wall hours x each).
    Readers apply their own price for a GPU-hour; see ``gpu_worth_cores``."""
    if points.empty:
        return points
    pts = points.copy()
    pts["cores"] = pd.to_numeric(pts.get("allocated_cpus", pts.get("threads")), errors="coerce")
    gpus = pd.to_numeric(pts["allocated_gpus"], errors="coerce") if "allocated_gpus" in pts else None
    default = (pts["device"] == "gpu").astype(float)
    pts["gpus"] = default if gpus is None else gpus.fillna(default)
    hours = pts["wall_s"] / 3600.0
    pts["core_hours"] = hours * pts["cores"]
    pts["gpu_hours"] = hours * pts["gpus"]
    return pts


def gpu_worth(cpu_s, cpu_cores, gpu_s, gpu_cores, gpus):
    """How many cores one GPU is worth for this pair: the GPU run (with the same cores)
    takes gpu_s where the CPU run takes cpu_s, so cpu_s x cpu_cores = gpu_s x
    (gpu_cores + gpus x worth). It's also the break-even price: if a GPU-hour costs
    fewer core-hours than this, the GPU run is the cheaper one. Negative: the CPU run
    is cheaper even with a free GPU."""
    if not gpu_s or not gpus:
        return None
    return (cpu_s * cpu_cores - gpu_s * gpu_cores) / (gpu_s * gpus)


def speedup_table(points: pd.DataFrame) -> pd.DataFrame:
    """CPU vs GPU at identical parameters, per tool (and best-of across tools)."""
    if points.empty:
        return points
    param_cols = [
        c
        for c in ("dataset", "n_src", "beam", "image_size", "pixel_scale_arcsec", "epsilon", "n_dir")
        if c in points
    ]
    rows = []
    for (task, tool, variant), grp in points.groupby(["task", "tool", "variant"], dropna=False):
        cpu = grp[grp["device"] == "cpu"]
        gpu = grp[grp["device"] == "gpu"]
        if cpu.empty or gpu.empty:
            continue
        m = cpu.merge(gpu, on=param_cols, suffixes=("_cpu", "_gpu"))
        for _, r in m.iterrows():
            rows.append(
                {
                    "task": task,
                    "tool": tool,
                    "variant": variant,
                    **{c: r[c] for c in param_cols},
                    "n_baseline": r.get("n_baseline_cpu"),
                    "n_vis": r.get("n_vis_cpu"),
                    "cpu_run": r.get("run_id_cpu"),
                    "gpu_run": r.get("run_id_gpu"),
                    "cpu_s": r["wall_s_cpu"],
                    "gpu_s": r["wall_s_gpu"],
                    "speedup": r["wall_s_cpu"] / r["wall_s_gpu"],
                    # What each run had: no price is applied here.
                    "cpu_cores": r.get("cores_cpu"),
                    "gpu_cores": r.get("cores_gpu"),
                    "gpus": r.get("gpus_gpu"),
                    "gpu_worth_cores": gpu_worth(
                        r["wall_s_cpu"],
                        r.get("cores_cpu"),
                        r["wall_s_gpu"],
                        r.get("cores_gpu"),
                        r.get("gpus_gpu"),
                    ),
                }
            )
    return pd.DataFrame(rows)


# The variant of a CPU tool run on a GPU node (the host control).
HOST_CONTROL = "gpu-node"
HOST_STAGES = ("int_deconvolution_s", "int_invert_s", "int_predict_s", "int_psf_s")


def host_control_table(points: pd.DataFrame) -> pd.DataFrame:
    """The same measurement on both node types, where host-control runs exist: each
    tool on the CPU node, CPU tools on the GPU node, and GPU tools, with wall time and
    the main stages. Separates the gridder from the host it ran on."""
    if points.empty or "variant" not in points or not (points["variant"] == HOST_CONTROL).any():
        return pd.DataFrame()
    cols = [c for c in PAIR_COLUMNS if c in points]
    keys = points.loc[points["variant"] == HOST_CONTROL, ["task", *cols]].drop_duplicates()
    sel = points.merge(keys, on=["task", *cols])
    node = sel["device"].map({"cpu": "CPU node", "gpu": "GPU node"})
    mode = sel.apply(
        lambda r: "CPU tool" if r["device"] == "cpu" or r["variant"] == HOST_CONTROL else "GPU tool", axis=1
    )
    out = sel.assign(node=node, mode=mode)
    keep = [
        "task",
        *cols,
        "tool",
        "node",
        "mode",
        "wall_s",
        *[c for c in HOST_STAGES if c in sel],
        "cpu_model",
    ]
    keep = [c for c in keep if c in out]
    return out[keep].sort_values(["task", *cols, "tool", "node"]).reset_index(drop=True)


# Parameters that make two points the same measurement, whatever the tool.
PAIR_COLUMNS = ("dataset", "n_src", "beam", "image_size", "pixel_scale_arcsec", "epsilon", "n_dir")


def best_speedup_table(points: pd.DataFrame) -> pd.DataFrame:
    """Fastest CPU tool vs fastest GPU tool, per task at identical parameters (any tools:
    e.g. GPU hyperdrive vs CPU DP3), with the speedup and the break-even GPU price."""
    if points.empty:
        return pd.DataFrame()
    if "variant" in points:
        points = points[points["variant"] != HOST_CONTROL]  # CPU tools on a GPU node: not GPU results
    cols = [c for c in PAIR_COLUMNS if c in points]
    rows = []
    for keys, grp in points.groupby(["task", *cols], dropna=False):
        cpu, gpu = grp[grp["device"] == "cpu"], grp[grp["device"] == "gpu"]
        if cpu.empty or gpu.empty:
            continue
        c, g = cpu.loc[cpu["wall_s"].idxmin()], gpu.loc[gpu["wall_s"].idxmin()]
        rows.append(
            {
                "task": keys[0],
                **dict(zip(cols, keys[1:], strict=True)),
                "cpu_run": c.get("run_id"),
                "gpu_run": g.get("run_id"),
                "cpu_tool": c["tool"],
                "cpu_s": c["wall_s"],
                "gpu_tool": g["tool"],
                "gpu_s": g["wall_s"],
                "speedup": c["wall_s"] / g["wall_s"],
                "cpu_cores": c.get("cores"),
                "gpu_cores": g.get("cores"),
                "gpus": g.get("gpus"),
                "gpu_worth_cores": gpu_worth(
                    c["wall_s"], c.get("cores"), g["wall_s"], g.get("cores"), g.get("gpus")
                ),
            }
        )
    return pd.DataFrame(rows)
