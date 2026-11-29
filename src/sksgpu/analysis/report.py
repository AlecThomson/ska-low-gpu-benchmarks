"""Write the parametric report: tables, plots, scaling fits and pipeline projections.

Output (in the given directory):
    summary.md      the report
    runs.csv        every measured repeat
    points.csv      median per run (with work and throughput)
    speedups.csv    CPU vs GPU at identical parameters
    axis_fits.csv   power-law slopes along each sweep axis
    work_models.csv fitted T = t0 + sum c_k W_k per tool/device
    projection.csv  pipeline scenarios (and AA*/AA4 extrapolation)
    plots/          runtime and throughput vs each axis, per task
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .aggregate import (
    AXIS_COLUMNS,
    WORK_UNITS,
    add_cost,
    load_records,
    points_frame,
    runs_frame,
    speedup_table,
)
from .scaling import axis_fits, fit_all, project

log = logging.getLogger(__name__)


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int = 200) -> str:
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return "_no data_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.head(max_rows).iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"| … {len(df) - max_rows} more rows (see CSV) |")
    return "\n".join(lines) + "\n"


def series_label(r) -> str:
    v = "" if r.get("variant", "release") == "release" else f" [{r['variant']}]"
    return f"{r['tool']} ({r['device']}){v}"


def axis_sections(points: pd.DataFrame, plot_dir: Path | None) -> str:
    """For each task and swept axis: runtime vs the axis, one column per tool/device."""
    out = []
    for task, tp in points.groupby("task"):
        out.append(f"\n### {task}\n")
        unit = WORK_UNITS.get(task)
        if unit:
            out.append(f"Throughput unit: {unit} per second.\n")
        axes = sorted({a for ax in tp["axes"] for a in (ax or ()) if a != "reference"})
        for axis in axes:
            col = AXIS_COLUMNS.get(axis, axis)
            sel = tp[tp["axes"].apply(lambda ax, a=axis: a in (ax or ()) or "reference" in (ax or ()))].copy()
            if col not in sel:
                continue
            sel["series"] = sel.apply(series_label, axis=1)
            pivot = sel.pivot_table(index=col, columns="series", values="wall_s", aggfunc="median")
            pivot = pivot.sort_index()
            out.append(f"\n**Runtime [s] vs {col}** (sweep axis `{axis}`; other axes at the reference)\n\n")
            tbl = pivot.reset_index()
            tbl.columns = [str(c) for c in tbl.columns]
            out.append(md_table(tbl, list(tbl.columns)))
            if plot_dir is not None and col != "beam" and len(pivot) > 1:
                path = _plot(pivot, task, col, plot_dir)
                if path:
                    out.append(f"\n![{task} vs {col}](plots/{path.name})\n")
    return "".join(out)


def _plot(pivot: pd.DataFrame, task: str, col: str, plot_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = pd.to_numeric(pd.Series(pivot.index), errors="coerce")
    for series in pivot.columns:
        style = "-o" if "(gpu)" in series else "--s"
        ax.plot(x, pivot[series].to_numpy(), style, label=series)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(col)
    ax.set_ylabel("runtime [s]")
    ax.set_title(task)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = plot_dir / f"{task}_vs_{col}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def scenario_params(cfg, params: dict) -> dict:
    from ..datasets import resolve_dataset

    ds = resolve_dataset(cfg, params)
    p = dict(params)
    p.update(
        n_station=ds.n_station, n_baseline=ds.n_baseline, n_chan=ds.n_chan, n_time=ds.n_time, n_vis=ds.n_vis
    )
    return p


def environment_section(runs: pd.DataFrame, records: list[dict]) -> str:
    lines = ["\n## Environment\n"]
    for dev in ("cpu", "gpu"):
        sub = runs[runs["device"] == dev] if "device" in runs else pd.DataFrame()
        if sub.empty:
            continue
        cpus = sorted({str(x) for x in sub.get("cpu_model", pd.Series()).dropna()})
        gpus = sorted({str(x) for x in sub.get("gpu_model", pd.Series()).dropna()})
        thr = sorted({str(x) for x in sub.get("threads", pd.Series()).dropna()})
        lines.append(
            f"- **{dev.upper()} runs**: CPU {', '.join(cpus) or '?'}; "
            f"GPU {', '.join(gpus) or 'n/a'}; threads {', '.join(thr)}"
        )
    builds = {}
    for r in records:
        b = r.get("build") or {}
        if b.get("sif"):
            builds[b["sif"]] = b
    for sif, b in sorted(builds.items()):
        flags = {k: b[k] for k in ("image", "march", "cuda_arch", "refs") if k in b}
        lines.append(f"- image `{Path(sif).name}`: {flags}")
    versions = next((r.get("versions") for r in records if r.get("versions")), None)
    if versions:
        lines.append(f"- configured versions: `{versions}`")
    return "\n".join(lines) + "\n"


def write_report(cfg, tier: str, results_dir: Path, out_dir: Path, include_invalid: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(results_dir)
    runs = runs_frame(records)
    weights = (cfg.cluster.get("billing_weights") if hasattr(cfg, "cluster") else None) or {}
    points = add_cost(points_frame(runs, include_invalid=include_invalid), weights)
    speed = speedup_table(points)
    billing = (
        points.groupby("device")["billing_units"].median().to_dict()
        if not points.empty and "billing_units" in points
        else {}
    )
    fits = axis_fits(points)
    models = fit_all(points)
    for name, df in (("runs", runs), ("points", points), ("speedups", speed), ("axis_fits", fits)):
        df.to_csv(out_dir / f"{name}.csv", index=False)
    wm = pd.DataFrame(
        [
            {
                "task": k[0],
                "tool": k[1],
                "device": k[2],
                "variant": k[3],
                "beam": k[4] if len(k) > 4 else None,
                **m.as_dict(),
            }
            for k, m in models.items()
        ]
    )
    wm.to_csv(out_dir / "work_models.csv", index=False)

    proj_frames = []
    stations = cfg.projection.get("extrapolate_stations") or {"AA2": 68}
    for name, sc in (cfg.projection.get("scenarios") or {}).items():
        try:
            base = scenario_params(cfg, sc["params"])
        except Exception as exc:  # noqa: BLE001
            log.warning("scenario %s: %s", name, exc)
            continue
        pf = project(models, sc, base, stations, billing)
        if not pf.empty:
            pf.insert(0, "scenario", name)
            proj_frames.append(pf)
    proj = pd.concat(proj_frames) if proj_frames else pd.DataFrame()
    proj.to_csv(out_dir / "projection.csv", index=False)

    n_failed = int((runs["status"] != "ok").sum()) if not runs.empty else 0
    n_invalid = int(runs["valid"].apply(lambda v: v is False).sum()) if "valid" in runs else 0
    md = [f"# SKA-Low AA2 + substations: GPU vs CPU benchmarks (tier {tier})\n"]
    md.append(
        f"{len(points)} measured points from {len(runs)} repeats; {n_failed} failed repeats; "
        f"{n_invalid} runs failed a correctness gate (excluded from conclusions, listed below).\n"
    )
    md.append(
        "\nEvery number is shown against the parameters that drive it (baselines, channels, timesteps, "
        "sky components, image size, beam model). Sweeps vary one axis at a time around the tier's "
        "reference point.\n"
    )
    md.append(environment_section(runs, records))
    md.append("\n## CPU vs GPU at identical parameters\n\n")
    w = (cfg.cluster.get("billing_weights") if hasattr(cfg, "cluster") else None) or {"cpu": 1.0, "gpu": 6.0}
    md.append(
        "`speedup` is CPU wall time / GPU wall time. `cost_speedup` compares allocation "
        f"units instead (wall hours x (cores x {w.get('cpu', 1.0)} + GPUs x {w.get('gpu', 6.0)}), the "
        "cluster's billing weights), i.e. what each answer costs to compute. Both runs get the same "
        "number of cores; the GPU run adds one GPU.\n\n"
    )
    md.append(
        md_table(
            speed.sort_values(["task", "tool"]) if not speed.empty else speed,
            [
                "task",
                "tool",
                "variant",
                "dataset",
                "n_baseline",
                "n_vis",
                "n_src",
                "beam",
                "image_size",
                "cpu_s",
                "gpu_s",
                "speedup",
                "cost_speedup",
            ],
        )
    )
    md.append("\n## Runtime vs parameters\n")
    md.append(axis_sections(points, out_dir / "plots") if not points.empty else "_no data_\n")
    md.append("\n## Scaling\n\nPower-law slope b in T ∝ x^b along each sweep axis:\n\n")
    md.append(md_table(fits, ["task", "tool", "device", "variant", "column", "slope", "n_points"]))
    md.append("\nWork models T = t0 + Σ c_k W_k (fitted, non-negative):\n\n")
    md.append(md_table(wm, list(wm.columns)))
    md.append("\n## Pipeline projection\n\n")
    md.append(
        "Repeat counts and parameters from `config/pipeline_projection.yaml` (assumptions, not "
        "measurements); the fastest fitted tool per device is used for each task.\n\n"
    )
    md.append(
        md_table(
            proj,
            [
                "scenario",
                "array",
                "n_station",
                "task",
                "repeats",
                "cpu_tool",
                "cpu_hours",
                "gpu_tool",
                "gpu_hours",
                "speedup",
                "cpu_alloc_units",
                "gpu_alloc_units",
                "cost_speedup",
            ],
        )
    )
    if not runs.empty:
        bad = runs[(runs["status"] != "ok") | (runs.get("valid", pd.Series(dtype=object)) == False)]  # noqa: E712
        if not bad.empty:
            md.append("\n## Failed or invalid runs\n\n")
            md.append(
                md_table(bad, ["run_id", "task", "tool", "device", "status", "exit_code", "valid", "log"])
            )
    path = out_dir / "summary.md"
    path.write_text("".join(md))
    return path
