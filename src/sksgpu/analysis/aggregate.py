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
                **{k: rec[k] for k in ("run_id", "status", "valid", "host", "build", "versions") if k in rec},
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


def add_cost(points: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Allocation cost per point, using the cluster's billing weights (per hour).

    billing_units = cpus x w_cpu + gpus x w_gpu (what the job was allocated), and
    cost_units = wall hours x billing_units.
    """
    if points.empty:
        return points
    w = {"cpu": 1.0, "gpu": 6.0, **(weights or {})}
    pts = points.copy()
    cpus = pd.to_numeric(pts.get("allocated_cpus", pts.get("threads")), errors="coerce")
    gpus = pd.to_numeric(pts.get("allocated_gpus"), errors="coerce") if "allocated_gpus" in pts else None
    if gpus is None:
        gpus = (pts["device"] == "gpu").astype(float)
    gpus = gpus.fillna((pts["device"] == "gpu").astype(float))
    pts["billing_units"] = cpus * float(w["cpu"]) + gpus * float(w["gpu"])
    pts["cost_units"] = pts["wall_s"] / 3600.0 * pts["billing_units"]
    return pts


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
                    "cpu_s": r["wall_s_cpu"],
                    "gpu_s": r["wall_s_gpu"],
                    "speedup": r["wall_s_cpu"] / r["wall_s_gpu"],
                    # Same comparison in allocation units (cores and GPUs weighted by billing).
                    "cost_speedup": (
                        r["cost_units_cpu"] / r["cost_units_gpu"]
                        if "cost_units_cpu" in r and r.get("cost_units_gpu")
                        else None
                    ),
                }
            )
    return pd.DataFrame(rows)
