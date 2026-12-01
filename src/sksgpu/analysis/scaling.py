"""Scaling fits and pipeline projections.

Two kinds of fit per (task, tool, device, variant[, beam]):

* per-axis power laws, T ~ x^b along each 1-D sweep (other axes fixed):
  the slope b says how a tool scales with baselines, sources, channels,
  image size, ... and is what the report plots.
* a work model, T = t0 + sum_k c_k W_k, over every point of the group,
  with task-specific work terms (below). Coefficients are non-negative, and
  the model is what the projection evaluates at pipeline-sized parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .aggregate import AXIS_COLUMNS, break_even_gpu_cores


def work_terms(task: str, p: dict) -> dict[str, float]:
    """Work terms for the linear model (plus an implicit constant t0)."""
    n_vis = float(p.get("n_vis", 0) or 0)
    if task in ("calibrate", "predict"):
        n_src = float(p.get("n_src", 1) or 1)
        return {"vis": n_vis, "vis_src": n_vis * n_src}
    if task in ("gridding", "degridding", "gridding_aterm", "kernel"):
        npix = float(p.get("image_size", 0) or 0) ** 2
        return {"vis": n_vis, "fft": npix * math.log2(npix) if npix > 1 else 0.0}
    if task in ("io", "simulate"):
        return {"vis": n_vis}
    if task.startswith("beam"):
        return {"dir": float(p.get("n_dir", 0) or 0)}
    return {"vis": n_vis}


def nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Small non-negative least squares (drop negative terms and refit)."""
    active = list(range(A.shape[1]))
    x = np.zeros(A.shape[1])
    while active:
        sol, *_ = np.linalg.lstsq(A[:, active], b, rcond=None)
        if np.all(sol >= 0):
            x[active] = sol
            return x
        active.pop(int(np.argmin(sol)))
    return x


@dataclass
class WorkModel:
    task: str
    terms: list[str]
    coef: np.ndarray  # [t0, c_1, ...]
    n_points: int
    rel_rms: float

    def predict(self, params: dict) -> float:
        w = work_terms(self.task, params)
        return float(
            self.coef[0] + sum(c * w.get(t, 0.0) for c, t in zip(self.coef[1:], self.terms, strict=True))
        )

    def as_dict(self) -> dict:
        return {
            "t0_s": self.coef[0],
            **{f"c_{t}": c for t, c in zip(self.terms, self.coef[1:], strict=True)},
            "n_points": self.n_points,
            "rel_rms": self.rel_rms,
        }


def fit_work_model(task: str, group: pd.DataFrame) -> WorkModel | None:
    if len(group) < 2:
        return None
    rows = [work_terms(task, r) for r in group.to_dict("records")]
    terms = sorted(rows[0])
    A = np.column_stack([np.ones(len(rows))] + [[r[t] for r in rows] for t in terms])
    y = group["wall_s"].to_numpy(dtype=float)
    # Weight by 1/y so small and large problems count equally (relative errors).
    w = 1.0 / np.maximum(y, 1e-9)
    scale = np.maximum(np.abs(A).max(axis=0), 1e-30)
    coef = nnls((A / scale) * w[:, None], y * w) / scale
    pred = A @ coef
    rel = float(np.sqrt(np.mean(((pred - y) / y) ** 2)))
    return WorkModel(task, terms, coef, len(rows), rel)


def power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Fit y = a x^b in log space; returns (a, b)."""
    m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(m) < 2 or len(np.unique(x[m])) < 2:
        return None
    b, loga = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return float(np.exp(loga)), float(b)


def axis_fits(points: pd.DataFrame) -> pd.DataFrame:
    """Power-law slope of runtime along every swept numeric axis."""
    rows = []
    if points.empty:
        return pd.DataFrame(rows)
    for (task, tool, device, variant), grp in points.groupby(
        ["task", "tool", "device", "variant"], dropna=False
    ):
        axes = sorted({a for ax in grp["axes"] for a in (ax or ()) if a != "reference"})
        for axis in axes:
            col = AXIS_COLUMNS.get(axis, axis)
            if col not in grp or col == "beam":
                continue
            sel = grp[grp["axes"].apply(lambda ax, a=axis: a in (ax or ()) or "reference" in (ax or ()))]
            x = pd.to_numeric(sel[col], errors="coerce").to_numpy(dtype=float)
            y = sel["wall_s"].to_numpy(dtype=float)
            fit = power_law(x, y)
            if fit:
                rows.append(
                    {
                        "task": task,
                        "tool": tool,
                        "device": device,
                        "variant": variant,
                        "axis": axis,
                        "column": col,
                        "slope": fit[1],
                        "prefactor": fit[0],
                        "n_points": int(len(sel)),
                    }
                )
    return pd.DataFrame(rows)


def fit_all(points: pd.DataFrame) -> dict[tuple, WorkModel]:
    models = {}
    if points.empty:
        return models
    keys = ["task", "tool", "device", "variant"] + (["beam"] if "beam" in points else [])
    for key, grp in points.groupby(keys, dropna=False):
        m = fit_work_model(key[0], grp)
        if m:
            models[key] = m
    return models


def scale_baselines(params: dict, n_station_target: int, n_station_ref: int) -> dict:
    """Scale a parameter set from one station count to another (baselines ~ N^2)."""
    p = dict(params)
    f = n_station_target / n_station_ref
    n_st = p["n_station"] * f
    p["n_station"] = n_st
    p["n_baseline"] = n_st * (n_st - 1) / 2
    p["n_vis"] = p["n_baseline"] * p["n_chan"] * p["n_time"]
    return p


def project(
    models: dict[tuple, WorkModel],
    scenario: dict,
    base_params: dict,
    station_counts: dict,
    allocation: dict | None = None,
) -> pd.DataFrame:
    """Projected CPU and GPU hours for a pipeline scenario, per task and in total.

    ``allocation`` is {device: (cores, gpus)} per run; with it, each row also has the
    core-hours and GPU-hours used and the break-even GPU price (in cores).

    For each task the fastest fitted tool on each device is used, at the
    scenario's parameters (and for each array size in ``station_counts``).
    """
    reps = scenario.get("repeats") or {}
    n_sub = float(reps.get("n_subbands", 1))
    task_map = {
        "calibrate": "calibrate",
        "predict": "predict",
        "gridding": "gridding",
        "degridding": "degridding",
    }
    rows = []
    ref_n = station_counts.get("AA2", 68)
    for label, n_st in station_counts.items():
        p = scale_baselines(base_params, n_st, ref_n) if n_st != ref_n else dict(base_params)
        for rk, task in task_map.items():
            if rk not in reps:
                continue
            count = float(reps[rk]) * n_sub
            best = {}
            for key, m in models.items():
                if key[0] != task:
                    continue
                if (
                    len(key) > 4
                    and "beam" in p
                    and key[4] not in (p["beam"], None)
                    and task in ("calibrate", "predict")
                ):
                    continue
                t = m.predict(p)
                dev = key[2]
                if dev not in best or t < best[dev][1]:
                    best[dev] = (key[1], t)
            row = {"array": label, "n_station": round(p["n_station"]), "task": task, "repeats": count}
            for dev in ("cpu", "gpu"):
                if dev in best:
                    row[f"{dev}_tool"] = best[dev][0]
                    row[f"{dev}_hours"] = best[dev][1] * count / 3600
            if "cpu_hours" in row and "gpu_hours" in row and row["gpu_hours"] > 0:
                row["speedup"] = row["cpu_hours"] / row["gpu_hours"]
            if allocation and "cpu_hours" in row and "gpu_hours" in row:
                (cc, _), (gc, g) = allocation.get("cpu", (None, 0)), allocation.get("gpu", (None, 0))
                if cc and gc is not None and g:
                    row["cpu_core_hours"] = row["cpu_hours"] * cc
                    row["gpu_core_hours"] = row["gpu_hours"] * gc
                    row["gpu_gpu_hours"] = row["gpu_hours"] * g
                    row["break_even_gpu_cores"] = break_even_gpu_cores(
                        row["cpu_hours"], cc, row["gpu_hours"], gc, g
                    )
            rows.append(row)
    return pd.DataFrame(rows)
