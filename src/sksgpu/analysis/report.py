"""Write the parametric report: tables, plots, scaling fits and pipeline projections.

Output (in the given directory):
    summary.md      the report
    runs.csv        every measured repeat
    points.csv      median per run (with work and throughput)
    speedups.csv    CPU vs GPU at identical parameters, same tool
    best_speedups.csv  fastest CPU tool vs fastest GPU tool, same parameters
    axis_fits.csv   power-law slopes along each sweep axis
    work_models.csv fitted T = t0 + sum c_k W_k per tool/device
    projection.csv  pipeline scenarios (and AA*/AA4 extrapolation)
    plots/          runtime and throughput vs each axis, per task
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from .aggregate import (
    AXIS_COLUMNS,
    WORK_UNITS,
    add_allocation,
    best_speedup_table,
    host_control_table,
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


# Where each tool's source comes from (as in docker-bake.hcl), for the versions table.
SOURCES = {
    "casacore": "https://github.com/casacore/casacore",
    "everybeam": "https://git.astron.nl/RD/EveryBeam",
    "oskar": "https://github.com/OxfordSKA/OSKAR",
    "aoflagger": "https://gitlab.com/aroffringa/aoflagger",
    "idg": "https://git.astron.nl/RD/idg",
    "dp3": "https://git.astron.nl/RD/DP3",
    "wsclean": "https://gitlab.com/aroffringa/wsclean",
    "hyperdrive": "https://github.com/AlecThomson/mwa_hyperdrive",
    "hyperbeam": "https://github.com/AlecThomson/mwa_hyperbeam",
    "sdp_func": "https://gitlab.com/ska-telescope/sdp/ska-sdp-func",
    "ducc0": "https://pypi.org/project/ducc0/",
    "python_casacore": "https://pypi.org/project/python-casacore/",
    "numpy": "https://pypi.org/project/numpy/",
    "cupy": "https://pypi.org/project/cupy-cuda12x/",
}


def _kind(ref: str) -> str:
    return "commit" if re.fullmatch(r"[0-9a-f]{7,40}", ref or "") else "tag/release"


def versions_data(records: list[dict]) -> dict:
    """The versions tested, as data: tools (ref, kind, source, images), images (target,
    build commit, flags) and the benchmark code's commits."""
    images: dict[tuple, dict] = {}
    for r in records:
        b = r.get("build") or {}
        if b.get("image"):
            images[(b["image"], b.get("target", ""))] = b
    tools: dict[str, dict] = {}
    for (image, target), b in sorted(images.items()):
        for tool, ref in (b.get("refs") or {}).items():
            t = tools.setdefault(tool, {"refs": set(), "images": set()})
            t["refs"].add(str(ref))
            t["images"].add(f"{image}-{target}")
    return {
        "tools": [
            {
                "tool": tool,
                "version": ", ".join(sorted(t["refs"])),
                "kind": ", ".join(sorted({_kind(x) for x in t["refs"]})),
                "source": SOURCES.get(tool, ""),
                "images": ", ".join(sorted(t["images"])),
            }
            for tool, t in sorted(tools.items())
        ],
        "images": [
            {
                "image": i,
                "target": tg,
                "revision": b.get("revision", ""),
                "cflags": b.get("cflags", ""),
                "cuda_arch": b.get("cuda_arch", ""),
            }
            for (i, tg), b in sorted(images.items())
        ],  # fmt: skip
        "code": sorted({str(r["code_commit"]) for r in records if r.get("code_commit")}),
    }


def environment_data(runs: pd.DataFrame) -> list[dict]:
    """Per device: CPU and GPU models and cores per run, for the dashboard's header."""
    out = []
    for dev in ("cpu", "gpu"):
        sub = runs[runs["device"] == dev] if not runs.empty and "device" in runs else pd.DataFrame()
        if sub.empty:
            continue

        def pick(c, sub=sub):
            return ", ".join(sorted({str(x) for x in sub[c].dropna()})) if c in sub else ""

        cores = sub["allocated_cpus"].dropna().median() if "allocated_cpus" in sub else None
        out.append({"device": dev, "cpu": pick("cpu_model"), "gpu": pick("gpu_model") if dev == "gpu" else "",
                    "cores": None if cores is None or cores != cores else int(cores)})  # fmt: skip
    return out


def versions_section(records: list[dict]) -> str:
    """Exactly what was tested: each tool's source ref as built into the images the
    runs used (their /opt/sksgpu-build.json), the images (target, the commit of this
    repository they were built from), and the benchmark code's commits."""
    images: dict[tuple, dict] = {}
    for r in records:
        b = r.get("build") or {}
        if b.get("image"):
            images[(b["image"], b.get("target", ""))] = b
    lines = ["\n## Versions tested\n"]
    if not images:
        return "\n".join(lines + ["", "No image build records in these results.", ""])
    tools: dict[str, dict] = {}
    for (image, target), b in sorted(images.items()):
        for tool, ref in (b.get("refs") or {}).items():
            t = tools.setdefault(tool, {"refs": set(), "images": set()})
            t["refs"].add(str(ref))
            t["images"].add(f"{image}-{target}")
    lines += [
        "",
        "Each tool at the source ref built into the images the runs used.",
        "",
        "| Tool | Version | Kind | Source | Images |",
        "|---|---|---|---|---|",
    ]
    for tool in sorted(tools):
        refs = sorted(tools[tool]["refs"])
        lines.append(
            f"| {tool} | {', '.join(f'`{x}`' for x in refs)} | {', '.join(sorted({_kind(x) for x in refs}))} "
            f"| {SOURCES.get(tool, '')} | {', '.join(sorted(tools[tool]['images']))} |"
        )
    lines += [
        "",
        "| Image | Target | Built from (this repository) | CPU flags | CUDA arch |",
        "|---|---|---|---|---|",
    ]
    for (image, target), b in sorted(images.items()):
        rev, flags, arch = b.get("revision", ""), b.get("cflags", ""), b.get("cuda_arch", "")
        lines.append(f"| {image} | {target} | `{rev}` | {flags} | {arch} |")
    code = sorted({str(r["code_commit"]) for r in records if r.get("code_commit")})
    if code:
        lines += ["", f"Benchmark code: {', '.join(f'`{c}`' for c in code)}."]
    return "\n".join(lines) + "\n"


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
    return "\n".join(lines) + "\n"


LOW_BREAK_EVEN = 32.0  # flag pairs where one GPU is worth fewer cores than this


def _cores(df: pd.DataFrame) -> str:
    """The cores each run had, as a number for the text (the median; "the same cores")."""
    if df.empty or "gpu_cores" not in df or df["gpu_cores"].dropna().empty:
        return "the same"
    return f"{df['gpu_cores'].dropna().median():g}"


def plain_break_even(df: pd.DataFrame) -> str:
    """What "GPU worth" means, in words, next to the formula."""
    n = _cores(df)
    return (
        f"In words: for a task, one GPU (alongside the same {n} cores) does the work of "
        f"{n} x `speedup` cores. Take away the {n} cores it still uses, and the GPU itself is "
        'worth `gpu_worth_cores` cores: "1 GPU = N cores". If a GPU-hour costs you fewer '
        "core-hours than that, the GPU run is the cheaper way to get the answer; if more, the CPU "
        "run is. Negative: the CPU run is cheaper even with a free GPU.\n\n"
    )


def headline_section(speed: pd.DataFrame, best: pd.DataFrame, low: float = LOW_BREAK_EVEN) -> str:
    """Medians per task from the two pair tables, and the pairs where the GPU is worth
    fewer than ``low`` cores. Numbers from the tables only."""
    lines = ["\n## Headline numbers\n"]
    if speed.empty and best.empty:
        return "\n".join([*lines, "", "No CPU/GPU pairs yet.", ""])
    lines += [
        "",
        "Medians over the CPU/GPU pairs of each task: the same tool on both devices, and the "
        "fastest tool on each device (GPU worth: how many cores one GPU is worth, explained under "
        '"CPU vs GPU" below).',
        "",
        "| Task | Same-tool pairs | Median speedup | GPU worth (cores) | Best-per-device pairs "
        "| Median speedup | GPU worth (cores) |",
        "|---|---|---|---|---|---|---|",
    ]

    def med(df, task, col):
        sub = df[df["task"] == task][col].dropna() if not df.empty else pd.Series(dtype=float)
        return (len(df[df["task"] == task]) if not df.empty else 0), (
            f"{sub.median():.3g}" if not sub.empty else "-"
        )

    tasks = sorted(set(speed.get("task", pd.Series(dtype=str))) | set(best.get("task", pd.Series(dtype=str))))
    for task in tasks:
        n_s, sp_s = med(speed, task, "speedup")
        _, w_s = med(speed, task, "gpu_worth_cores")
        n_b, sp_b = med(best, task, "speedup")
        _, w_b = med(best, task, "gpu_worth_cores")
        lines.append(f"| {task} | {n_s} | {sp_s} | {w_s} | {n_b} | {sp_b} | {w_b} |")
    flagged = []
    if not speed.empty:
        for (task, tool), g in speed[speed["gpu_worth_cores"] < low].groupby(["task", "tool"]):
            flagged.append((task, f"{tool} (same tool)", g))
    if not best.empty:
        low_best = best[best["gpu_worth_cores"] < low]
        for (task, ct, gt), g in low_best.groupby(["task", "cpu_tool", "gpu_tool"]):
            flagged.append((task, f"{ct} (CPU) vs {gt} (GPU)", g))
    if flagged:
        lines += [
            "",
            f"Pairs where one GPU is worth fewer than {low:g} cores:",
            "",
            "| Task | Pair | Pairs | Median speedup | GPU worth (cores), median | lowest |",
            "|---|---|---|---|---|---|",
        ]
        for task, pair, g in sorted(flagged, key=lambda f: (f[0], f[1])):
            w, sp = g["gpu_worth_cores"], g["speedup"].median()
            lines.append(f"| {task} | {pair} | {len(g)} | {sp:.3g} | {w.median():.3g} | {w.min():.3g} |")
    return "\n".join(lines) + "\n"


def write_report(
    cfg,
    tier: str,
    results_dir: Path,
    out_dir: Path,
    include_invalid: bool = False,
    planned: set[str] | None = None,
    records: list[dict] | None = None,
    not_done: list[dict] | None = None,
) -> Path:
    """The report on a tier's results: ``records`` (from the results database: the
    done runs' measurements), or else every record in ``results_dir``'s files. With
    ``planned`` (run ids of the tier's current plan), records of runs no longer
    planned are left out. ``not_done`` (run, state, reason) are listed at the end."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(results_dir) if records is None else records
    n_unplanned = 0
    if planned is not None:
        kept = [r for r in records if r.get("run_id") in planned]
        n_unplanned = len({r.get("run_id") for r in records} - planned)
        records = kept
    runs = runs_frame(records)
    points = add_allocation(points_frame(runs, include_invalid=include_invalid))
    speed = speedup_table(points)
    best = best_speedup_table(points)
    host = host_control_table(points)
    allocation = (
        {
            dev: (float(g["cores"].median()), float(g["gpus"].median()))
            for dev, g in points.groupby("device")
            if g["cores"].notna().any()
        }
        if not points.empty and "cores" in points
        else {}
    )
    fits = axis_fits(points)
    models = fit_all(points)
    for name, df in (
        ("runs", runs),
        ("points", points),
        ("speedups", speed),
        ("best_speedups", best),
        ("host_control", host),
        ("axis_fits", fits),
    ):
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
        pf = project(models, sc, base, stations, allocation)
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
    if n_unplanned:
        md.append(
            f"\nLeft out: results of {n_unplanned} runs no longer in tier {tier}'s plan "
            "(e.g. tools dropped since they ran).\n"
        )
    md.append(
        "\nEvery number is shown against the parameters that drive it (baselines, channels, timesteps, "
        "sky components, image size, beam model). Sweeps vary one axis at a time around the tier's "
        "reference point.\n"
    )
    md.append(headline_section(speed, best))
    md.append(environment_section(runs, records))
    md.append(versions_section(records))
    md.append("\n## CPU vs GPU at identical parameters\n\n")
    md.append(
        "`speedup` is CPU wall time / GPU wall time. Both runs get the same number of cores "
        "(`cpu_cores`, `gpu_cores`); the GPU run adds `gpus` GPUs. No price is applied.\n\n"
        "**GPU worth, and your own price for a GPU.** One GPU is worth `gpu_worth_cores` = "
        "(cpu_s x cpu_cores - gpu_s x gpu_cores) / (gpu_s x gpus) cores. If one GPU-hour costs "
        "you as much as p core-hours, the CPU run costs `cpu_s x cpu_cores` and the GPU run "
        "`gpu_s x (gpu_cores + gpus x p)` (in core-seconds): the GPU run is the cheaper one for "
        "any p below the GPU worth. "
        "A negative value means the CPU run is cheaper even with a free GPU. The raw times and "
        "allocations are in `speedups.csv` and `points.csv`.\n\n"
    )
    md.append(plain_break_even(speed if not speed.empty else best))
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
                "cpu_cores",
                "gpu_cores",
                "gpus",
                "gpu_worth_cores",
            ],
        )
    )
    md.append("\n### Fastest tool on each device\n\n")
    md.append(
        "For each task at identical parameters, the fastest CPU tool against the fastest GPU tool "
        "(any tools, e.g. GPU hyperdrive vs CPU DP3); also in `best_speedups.csv`.\n\n"
    )
    md.append(
        md_table(
            best.sort_values(["task", "speedup"]) if not best.empty else best,
            [
                "task",
                "dataset",
                "n_src",
                "beam",
                "image_size",
                "cpu_tool",
                "cpu_s",
                "gpu_tool",
                "gpu_s",
                "speedup",
                "gpu_worth_cores",
            ],
        )
    )
    if not host.empty:
        md.append("\n### Same tools on both node types\n\n")
        md.append(
            "The GPU nodes have a different CPU from the CPU nodes, so the CPU tools also ran on a "
            "GPU node (in CPU mode, `variant` gpu-node). GPU tool vs CPU tool on the GPU node is "
            "the tool alone; the same CPU tool on both nodes is the host. Stage times are WSClean's "
            "own; deconvolution always runs on the CPU. Also in `host_control.csv`.\n\n"
        )
        md.append(md_table(host, list(host.columns)))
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
                "cpu_core_hours",
                "gpu_core_hours",
                "gpu_gpu_hours",
                "gpu_worth_cores",
            ],
        )
    )
    if not_done:
        nd = pd.DataFrame(not_done)
        md.append(f"\n## Runs not done ({len(nd)})\n\n")
        md.append("Not in the numbers above; their state and the reason, from the results database.\n\n")
        md.append(md_table(nd.sort_values(["state", "run"]), ["run_id", "run", "state", "reason"]))
    if not runs.empty:
        bad = runs[(runs["status"] != "ok") | (runs.get("valid", pd.Series(dtype=object)) == False)]  # noqa: E712
        if not bad.empty:
            md.append("\n## Failed or invalid runs\n\n")
            md.append(
                md_table(bad, ["run_id", "task", "tool", "device", "status", "exit_code", "valid", "log"])
            )
    path = out_dir / "summary.md"
    path.write_text("".join(md))
    # The shareable dashboard, from the same tables.
    from .dashboard import dashboard_data, write_dashboard

    write_dashboard(
        out_dir,
        dashboard_data(
            tier, points, speed, best, versions_data(records), not_done, environment_data(runs), host
        ),
    )
    return path
