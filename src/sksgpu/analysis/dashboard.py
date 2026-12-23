"""A single-file, shareable dashboard of a tier's results: ``dashboard.html``.

Written by ``sksgpu report`` next to ``summary.md``. The data is embedded as one
JSON blob; the page is plain HTML/CSS/JS (charts: Plotly from a pinned CDN), so it
needs no server: open it in a browser, send it, or publish it anywhere static.

Sections: headline numbers per task, scaling along each sweep axis, an explorer
of every CPU/GPU pair (same tool, or fastest tool per device) with each run's
details, runs not done (state and reason), versions tested, method notes.
"""

from __future__ import annotations

import contextlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"

# Which point column each sweep axis moves (for the scaling plots).
AXIS_X = {
    "n_src": ("n_src", "sky model components"),
    "bandwidth_hz": ("n_chan", "channels"),
    "duration_s": ("n_time", "timesteps"),
    "array": ("n_baseline", "baselines (array)"),
    "image_size": ("image_size", "image size [pixels]"),
    "n_dir": ("n_dir", "directions"),
    "beam": ("beam", "beam model"),
    "epsilon": ("epsilon", "accuracy (epsilon)"),
    "pixel_scale_arcsec": ("pixel_scale_arcsec", "pixel scale [arcsec]"),
}

# What each task measures (the tools come from the results).
TASKS = {
    "calibrate": "Direction-independent gain calibration: predict the sky model's visibilities "
    "(with the station beam) and solve for full-Jones gains per station, per solution interval and "
    "channel, on baselines over 250 wavelengths.",
    "predict": "Predict the sky model's visibilities (with the station beam) and subtract them "
    "from the data, writing a new Measurement Set.",
    "gridding": "Make a dirty image from the visibilities with WSClean (no deconvolution): "
    "gridding and FFT, including reading the data.",
    "degridding": "Predict visibilities from a model image with WSClean (FFT and degridding), "
    "including writing them.",
    "gridding_aterm": "Gridding with the station beam applied as A-terms (IDG).",
    "clean": "A real clean with WSClean: a fixed number of major cycles, each gridding the "
    "residuals and degridding the model, in one run. Deconvolution (minor cycles) runs on the CPU "
    "for every gridder.",
    "kernel": "The gridding kernel alone, on visibilities already in memory (no file I/O).",
    "io": "Read every visibility of a dataset once: the I/O floor.",
    "beam_element": "Evaluate the antenna element pattern for N directions.",
    "beam_station": "Evaluate the station beam (all elements, beamformed) for N directions.",
}

# What each array is (config/array.yaml).
ARRAYS = {
    "aa2": "AA2: 68 full SKA-Low stations (38 m, 256 antennas each)",
    "aa2_sub18_s": "AA2 with the 16 stations of clusters S8-S10 each split into 4 substations "
    "of ~18 m: 116 stations",
    "aa2_sub12_s": "AA2 with the 16 stations of clusters S8-S10 each split into 9 substations "
    "of ~12 m: 196 stations",
    "aa2_sub18_all": "AA2 with every station split into 4 substations of ~18 m: 272 stations",
    "smoke": "Smoke test: 3 full stations and 8 substations",
    "smoke_nosub": "Smoke test: 5 full stations",
}

DATASET_FIELDS = (
    "dataset", "array", "n_station", "n_baseline", "max_baseline_m", "n_chan", "channel_width_hz",
    "bandwidth_hz", "n_time", "integration_s", "duration_s", "n_vis",
)  # fmt: skip


def dataset_rows(points: pd.DataFrame) -> list[dict]:
    """One row per dataset the runs used, with what it is."""
    if points is None or points.empty or "dataset" not in points:
        return []
    cols = [c for c in DATASET_FIELDS if c in points.columns]
    ds = points[points["dataset"].notna()][cols].drop_duplicates("dataset").sort_values("dataset")
    out = _rows(ds)
    for r in out:
        r["array_description"] = ARRAYS.get(r.get("array"), "")
    return out


def task_rows(points: pd.DataFrame) -> list[dict]:
    """Each task: what it measures, and the tools run on each device."""
    tasks = sorted(set(points["task"])) if points is not None and not points.empty else []
    out = []
    for t in tasks:
        sub = points[points["task"] == t]
        if "variant" in sub:
            sub = sub[sub["variant"] != "gpu-node"]  # the host control: CPU tools, listed under CPU
        tools = {d: sorted(set(sub[sub["device"] == d]["tool"])) for d in ("cpu", "gpu")}
        out.append({"task": t, "what": TASKS.get(t, ""), "cpu_tools": ", ".join(tools["cpu"]),
                    "gpu_tools": ", ".join(tools["gpu"])})  # fmt: skip
    return out


RUN_FIELDS = (
    "run_id", "task", "tool", "device", "dataset", "array", "n_src", "beam", "image_size",
    "pixel_scale_arcsec", "epsilon", "n_dir", "n_station", "n_baseline", "n_chan", "n_time", "n_vis",
    "wall_s", "wall_q1", "wall_q3", "n_repeats", "measured_once", "valid", "peak_rss_gb",
    "gpu_util_mean_pct", "gpu_energy_j", "cpu_energy_j", "cores", "gpus", "hostname", "cpu_model",
    "gpu_model", "code_commit", "attempt", "throughput", "staged_on", "variant",
)  # fmt: skip


def _clean(v):
    """JSON-safe: NaN/inf to None, numpy scalars to Python, tuples to lists."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (list, tuple, dict, str)):
        with contextlib.suppress(ValueError, AttributeError):
            v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (str, int, float, bool)):
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _rows(df: pd.DataFrame, cols=None) -> list[dict]:
    if df is None or df.empty:
        return []
    cols = [c for c in (cols or df.columns) if c in df.columns]
    return [{c: _clean(r[c]) for c in cols} for _, r in df.iterrows()]


def run_rows(points: pd.DataFrame) -> list[dict]:
    """Each measured run (median over repeats) with what the details panel shows."""
    out = []
    if points is None or points.empty:
        return out
    stage_cols = [c for c in points.columns if c.startswith("int_")]
    for _, r in points.iterrows():
        d = {c: _clean(r[c]) for c in RUN_FIELDS if c in points.columns}
        stages = {}
        for c in stage_cols:
            v = _clean(r[c])
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                stages[c[4:]] = v
        d["stages"] = stages
        d["axes"] = (
            _clean(list(r["axes"])) if "axes" in points.columns and isinstance(r["axes"], tuple) else []
        )
        out.append(d)
    return out


def headline(speed: pd.DataFrame, best: pd.DataFrame, low: float = 32.0) -> dict:
    """Per task: pair counts, median speedup and GPU worth (same tool; fastest per device),
    the best pair; and the pairs where a GPU is worth fewer than ``low`` cores."""
    tasks = sorted(set(speed.get("task", pd.Series(dtype=str))) | set(best.get("task", pd.Series(dtype=str))))
    cards = []
    for t in tasks:
        s = speed[speed["task"] == t] if not speed.empty else pd.DataFrame()
        b = best[best["task"] == t] if not best.empty else pd.DataFrame()

        def med(df, col):
            v = df[col].dropna() if not df.empty and col in df else pd.Series(dtype=float)
            return _clean(float(v.median())) if not v.empty else None

        top = None
        if not b.empty:
            r = b.loc[b["speedup"].idxmax()]
            top = {k: _clean(r.get(k)) for k in ("cpu_tool", "gpu_tool", "speedup", "dataset", "n_src", "beam",
                                                  "image_size", "gpu_worth_cores")}  # fmt: skip
        cards.append({
            "task": t,
            "same_pairs": len(s), "same_speedup": med(s, "speedup"), "same_w": med(s, "gpu_worth_cores"),
            "best_pairs": len(b), "best_speedup": med(b, "speedup"), "best_w": med(b, "gpu_worth_cores"),
            "top": top,
        })  # fmt: skip
    flagged = []
    if not speed.empty and "gpu_worth_cores" in speed:
        for (t, tool), g in speed[speed["gpu_worth_cores"] < low].groupby(["task", "tool"]):
            flagged.append({"task": t, "pair": f"{tool} (same tool)", "n": len(g),
                            "speedup": _clean(float(g["speedup"].median())),
                            "w": _clean(float(g["gpu_worth_cores"].median()))})  # fmt: skip
    if not best.empty and "gpu_worth_cores" in best:
        low_b = best[best["gpu_worth_cores"] < low]
        for (t, ct, gt), g in low_b.groupby(["task", "cpu_tool", "gpu_tool"]):
            flagged.append({"task": t, "pair": f"{ct} (CPU) vs {gt} (GPU)", "n": len(g),
                            "speedup": _clean(float(g["speedup"].median())),
                            "w": _clean(float(g["gpu_worth_cores"].median()))})  # fmt: skip
    return {"cards": cards, "flagged": flagged, "low": low}


def dashboard_data(
    tier: str,
    points: pd.DataFrame,
    speed: pd.DataFrame,
    best: pd.DataFrame,
    versions: dict | None = None,
    not_done: list[dict] | None = None,
    environment: list[dict] | None = None,
    host: pd.DataFrame | None = None,
) -> dict:
    return {
        "tier": tier,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "headline": headline(speed, best),
        "runs": run_rows(points),
        "pairs": _rows(speed),
        "best": _rows(best),
        "not_done": [_clean(x) for x in (not_done or [])],
        "host": _rows(host) if host is not None else [],
        "versions": _clean(versions or {}),
        "environment": _clean(environment or []),
        "axes": {k: {"col": c, "label": lbl} for k, (c, lbl) in AXIS_X.items()},
        "datasets": dataset_rows(points),
        "tasks": task_rows(points),
    }


def write_dashboard(out_dir: Path, data: dict) -> Path:
    """Write ``dashboard.html`` with ``data`` embedded."""
    blob = json.dumps(data, allow_nan=False, separators=(",", ":"))
    blob = blob.replace("</", "<\\/")  # never closes the script tag early
    html = (
        TEMPLATE.replace("__PLOTLY__", PLOTLY)
        .replace("__DATA__", blob)
        .replace("__TIER__", str(data["tier"]))
    )
    path = Path(out_dir) / "dashboard.html"
    path.write_text(html)
    return path


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SKA-Low GPU benchmarks: tier __TIER__</title>
<script src="__PLOTLY__"></script>
<style>
:root{--bg:#fafaf9;--panel:#fff;--ink:#1c1917;--muted:#6b6560;--line:#e7e5e4;--accent:#2563eb;--good:#15803d;--bad:#b91c1c;--chip:#f1f5f9}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121212;--panel:#1c1c1e;--ink:#f2f2f2;--muted:#a1a1aa;--line:#2e2e33;--accent:#60a5fa;--good:#4ade80;--bad:#f87171;--chip:#26262b}}
:root[data-theme=dark]{--bg:#121212;--panel:#1c1c1e;--ink:#f2f2f2;--muted:#a1a1aa;--line:#2e2e33;--accent:#60a5fa;--good:#4ade80;--bad:#f87171;--chip:#26262b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:.2rem 0}h2{font-size:1.15rem;margin:2rem 0 .6rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}
.muted{color:var(--muted)}.small{font-size:.85rem}
nav{position:sticky;top:0;background:var(--bg);padding:.5rem 0;z-index:2;display:flex;gap:.8rem;flex-wrap:wrap;border-bottom:1px solid var(--line)}
nav a{color:var(--accent);text-decoration:none;font-size:.9rem}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
.card h3{margin:0 0 .3rem;font-size:1rem;text-transform:capitalize}
.big{font-size:1.9rem;font-weight:650;line-height:1.1}.big small{font-size:.9rem;font-weight:400;color:var(--muted)}
.w{font-size:.9rem}.pos{color:var(--good)}.neg{color:var(--bad)}
table{border-collapse:collapse;width:100%;background:var(--panel);font-size:.85rem}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{cursor:pointer;user-select:none;position:sticky;top:0;background:var(--panel)}
tbody tr:hover{background:var(--chip);cursor:pointer}
.scroll{overflow:auto;max-height:520px;border:1px solid var(--line);border-radius:8px}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:.5rem 0}
select,input,button{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
.plot{background:var(--panel);border:1px solid var(--line);border-radius:8px;min-height:360px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:800px){.grid2{grid-template-columns:1fr}}
#detail{background:var(--panel);border:1px solid var(--accent);border-radius:10px;padding:12px;margin-top:12px;display:none}
#detail pre{white-space:pre-wrap;font-size:.8rem;margin:0}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;font-size:.85rem}
#tasks td:nth-child(2),#datasets td:nth-child(2){white-space:normal;min-width:260px}
.chip{display:inline-block;background:var(--chip);border-radius:999px;padding:0 8px;font-size:.8rem;margin:1px}
</style>
</head>
<body>
<main>
<header>
<h1>SKA-Low GPU vs CPU benchmarks: tier <span id="tier"></span></h1>
<div class="muted small" id="meta"></div>
</header>
<nav><a href="#headline">Headline</a><a href="#measured">What's measured</a><a href="#scaling">Scaling</a><a href="#explorer">Explorer</a><a href="#host" id="host-link">Same host</a><a href="#notdone">Not done</a><a href="#versions">Versions</a><a href="#method">Method</a>
<button id="theme" class="small" title="light / dark">◐</button></nav>

<section id="headline"><h2>Headline numbers</h2>
<p class="small muted" id="wexplain"></p>
<div class="cards" id="cards"></div>
<h3 class="small">Pairs where one GPU is worth fewer than <span id="lowval"></span> cores</h3>
<div class="scroll" style="max-height:300px"><table id="flagged"></table></div>
</section>

<section id="measured"><h2>What's measured</h2>
<h3 class="small">Tasks</h3><div class="scroll" style="max-height:420px"><table id="tasks"></table></div>
<h3 class="small">Datasets</h3><p class="small muted">Simulated SKA-Low observations at 140 MHz. A dataset's name is its array, channels (ch) and timesteps (t).</p>
<div class="scroll" style="max-height:420px"><table id="datasets"></table></div>
</section>

<section id="scaling"><h2>Scaling</h2>
<div class="controls"><label>Task <select id="s-task"></select></label><label>Along <select id="s-axis"></select></label>
<label><input type="checkbox" id="s-log" checked> log axes</label></div>
<div class="grid2"><div class="plot" id="p-time"></div><div class="plot" id="p-speed"></div></div>
</section>

<section id="explorer"><h2>Explorer</h2>
<div class="controls">
<button id="mode-same" class="on">Same tool on both devices</button><button id="mode-best">Fastest tool on each device</button>
<select id="f-task"><option value="">all tasks</option></select>
<select id="f-dataset"><option value="">all datasets</option></select>
<select id="f-beam"><option value="">all beams</option></select>
<input id="f-text" placeholder="search…" size="14">
</div>
<div class="scroll"><table id="pairs"></table></div>
<div id="detail"></div>
</section>

<section id="host"><h2>Same tools on both node types</h2>
<p class="small muted">The GPU nodes have a different CPU from the CPU nodes. Here the CPU tools also ran on a GPU node (in CPU mode), so a GPU tool can be compared with a CPU tool on the same host, and the host's own effect read off the same tool on both nodes. Stage times are WSClean's own; deconvolution always runs on the CPU.</p>
<div class="scroll" style="max-height:420px"><table id="hc"></table></div></section>

<section id="notdone"><h2>Runs not done</h2><p class="small muted">Not in the numbers above: their state and the reason, from the results database.</p>
<div class="scroll" style="max-height:360px"><table id="nd"></table></div></section>

<section id="versions"><h2>Versions tested</h2><div class="scroll" style="max-height:360px"><table id="vt"></table></div>
<p class="small muted" id="vcode"></p><div class="scroll" style="max-height:240px"><table id="vi"></table></div></section>

<section id="method"><h2>Method and caveats</h2>
<ul class="small">
<li>CPU and GPU runs get the same number of cores; the GPU run adds one GPU. Each run is a warm-up plus repeats (median shown), or measured once if its first execution is long.</li>
<li>Times are whole-run wall times: container start, data I/O and the tool's work.</li>
<li><b>No price is applied to a GPU.</b> GPU worth = (cpu_s × cpu_cores − gpu_s × gpu_cores) / (gpu_s × gpus) cores: what one GPU is worth, in cores, for that pair. If a GPU-hour costs you fewer core-hours than that, the GPU run is the cheaper one; negative means the CPU run is cheaper even with a free GPU.</li>
<li>Runs not done (timeouts, failures) are listed separately and are not in the medians.</li>
</ul></section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s);
const fmt = (v, d=3) => {
  if (v==null) return '–';
  if (typeof v!=='number') return v;
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return v.toLocaleString('en');  // 1,000 sources, 8,192 px
  if (Math.abs(v) >= 1e6 || (Math.abs(v) < 1e-3 && v !== 0)) return v.toExponential(2);
  return (+v.toPrecision(d)).toLocaleString('en', {maximumSignificantDigits: d});
};
const esc = s => String(s==null?'':s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const byId = Object.fromEntries(D.runs.map(r => [r.run_id, r]));
$('#tier').textContent = D.tier;

// Header: generated, hardware, code.
const env = (D.environment||[]).map(e => `${e.device.toUpperCase()}: ${esc(e.cpu||'?')}${e.gpu ? ' + '+esc(e.gpu) : ''}, ${esc(e.cores||'?')} cores`).join(' · ');
$('#meta').innerHTML = `Generated ${esc(D.generated)} · ${env}` + (D.versions.code && D.versions.code.length ? ` · code <code>${esc(D.versions.code.join(', '))}</code> · <a href="#versions">versions tested</a>` : '');

// Theme toggle.
$('#theme').onclick = () => { const r=document.documentElement; r.dataset.theme = r.dataset.theme==='dark' ? 'light' : 'dark'; drawScaling(); };

// Headline.
const H = D.headline; $('#lowval').textContent = H.low;
$('#wexplain').innerHTML = `Speedup is CPU time / GPU time, with the same cores on both. <b>GPU worth</b>: how many cores one GPU is worth for the task (1 GPU = N cores). If a GPU-hour costs you fewer core-hours than that, the GPU run is the cheaper way to the answer.`;
const taskWhat = Object.fromEntries((D.tasks||[]).map(t => [t.task, t.what]));
const sign = v => v==null ? '' : (v>=0 ? 'pos' : 'neg');
// "12× faster on the GPU" / "1.3× faster on the CPU", from a CPU/GPU time ratio.
const faster = (s, small=false) => s==null ? '–' : (s>=1 ? `${fmt(s)}×${small?'':'<small>'} faster on the GPU${small?'':'</small>'}`
                                                         : `${fmt(1/s)}×${small?'':'<small>'} faster on the CPU${small?'':'</small>'}`);
$('#cards').innerHTML = H.cards.map(c => {
  const t = c.top ? `<div class="small muted">Best: ${esc(c.top.gpu_tool)} (GPU) ${fmt(c.top.speedup)}× over ${esc(c.top.cpu_tool)} (CPU)` +
    `${c.top.dataset ? ' on '+esc(c.top.dataset):''}${c.top.n_src!=null ? ', '+fmt(c.top.n_src)+' sources':''}${c.top.image_size!=null ? ', '+fmt(c.top.image_size)+' px':''}</div>` : '';
  return `<div class="card"><h3>${esc(c.task.replace('_',' '))}</h3>
  <div class="small muted">${esc(taskWhat[c.task]||'')}</div>
  <div class="big">${faster(c.best_speedup)}</div>
  <div class="small">1 GPU is worth <b class="${sign(c.best_w)}">${fmt(c.best_w)}</b> cores</div>
  <div class="small muted">Median over ${c.best_pairs} comparisons on identical inputs, each the fastest CPU tool vs the fastest GPU tool.</div>
  <div class="small" style="margin-top:4px">Same tool on both: ${faster(c.same_speedup, true)}, 1 GPU = ${fmt(c.same_w)} cores (median of ${c.same_pairs})</div>${t}</div>`;
}).join('');
table('#flagged', ['task','pair','n','speedup','w'], H.flagged, {n:'pairs', speedup:'median speedup', w:'GPU worth (cores), median'});
table('#tasks', ['task','what','cpu_tools','gpu_tools'], D.tasks||[], {what:'what it measures', cpu_tools:'CPU tools', gpu_tools:'GPU tools'});
table('#datasets', ['dataset','array_description','n_station','n_baseline','max_baseline_m','n_chan','channel_width_hz','bandwidth_hz','n_time','integration_s','duration_s','n_vis'],
  D.datasets||[], {array_description:'array', n_station:'stations', n_baseline:'baselines', max_baseline_m:'longest baseline [m]', n_chan:'channels', channel_width_hz:'channel width [Hz]',
  bandwidth_hz:'bandwidth [Hz]', n_time:'timesteps', integration_s:'integration [s]', duration_s:'duration [s]', n_vis:'visibilities'});

// Generic table with sortable headers; rows clickable if onRow given.
function table(sel, cols, rows, names={}, onRow=null) {
  const el = $(sel); let sortCol=null, asc=true;
  function render() {
    const rs = rows.slice();
    if (sortCol) rs.sort((a,b) => { const x=a[sortCol], y=b[sortCol]; if (x==null) return 1; if (y==null) return -1; return (x>y?1:x<y?-1:0)*(asc?1:-1); });
    el.innerHTML = '<thead><tr>' + cols.map(c => `<th data-c="${c}">${esc(names[c]||c)}${sortCol===c?(asc?' ▲':' ▼'):''}</th>`).join('') + '</tr></thead><tbody>' +
      (rs.length ? rs.map((r,i) => `<tr data-i="${rows.indexOf(r)}">` + cols.map(c => `<td class="${(c==='w'||c==='gpu_worth_cores')&&typeof r[c]==='number'?sign(r[c]):''}">${esc(fmt(r[c]))}</td>`).join('') + '</tr>').join('')
                 : `<tr><td colspan="${cols.length}" class="muted">none</td></tr>`) + '</tbody>';
    el.querySelectorAll('th').forEach(th => th.onclick = () => { const c=th.dataset.c; asc = sortCol===c ? !asc : true; sortCol=c; render(); });
    if (onRow) el.querySelectorAll('tbody tr[data-i]').forEach(tr => tr.onclick = () => onRow(rows[+tr.dataset.i]));
  }
  render();
}

// Explorer.
let mode = 'same';
const uniq = (arr, k) => [...new Set(arr.map(r => r[k]).filter(v => v!=null))].sort();
const allPairs = () => mode==='same' ? D.pairs : D.best;
function fillSel(sel, vals){ const el=$(sel); vals.forEach(v => el.insertAdjacentHTML('beforeend', `<option>${esc(v)}</option>`)); }
fillSel('#f-task', uniq(D.pairs.concat(D.best), 'task')); fillSel('#f-dataset', uniq(D.pairs.concat(D.best), 'dataset')); fillSel('#f-beam', uniq(D.pairs.concat(D.best), 'beam'));
function drawPairs() {
  const t=$('#f-task').value, ds=$('#f-dataset').value, bm=$('#f-beam').value, q=$('#f-text').value.toLowerCase();
  const rows = allPairs().filter(r => (!t||r.task===t)&&(!ds||r.dataset===ds)&&(!bm||r.beam===bm)&&(!q||JSON.stringify(r).toLowerCase().includes(q)));
  const cols = mode==='same' ? ['task','tool','dataset','n_src','beam','image_size','cpu_s','gpu_s','speedup','gpu_worth_cores']
                             : ['task','dataset','n_src','beam','image_size','cpu_tool','cpu_s','gpu_tool','gpu_s','speedup','gpu_worth_cores'];
  table('#pairs', cols, rows, {gpu_worth_cores:'GPU worth (cores)', cpu_s:'CPU s', gpu_s:'GPU s'}, showDetail);
}
['#f-task','#f-dataset','#f-beam'].forEach(s => $(s).onchange = drawPairs); $('#f-text').oninput = drawPairs;
$('#mode-same').onclick = () => { mode='same'; $('#mode-same').classList.add('on'); $('#mode-best').classList.remove('on'); drawPairs(); };
$('#mode-best').onclick = () => { mode='best'; $('#mode-best').classList.add('on'); $('#mode-same').classList.remove('on'); drawPairs(); };
function runCard(r, title) {
  if (!r) return `<div><b>${title}</b><div class="muted small">details not recorded</div></div>`;
  const kv = [['run', r.run_id], ['tool', r.variant==='gpu-node' ? r.tool+' (CPU tool on a GPU node)' : r.tool], ['wall (median)', fmt(r.wall_s)+' s'], ['spread (IQR)', r.measured_once ? 'measured once' : `${fmt(r.wall_q1)}–${fmt(r.wall_q3)} s over ${r.n_repeats} repeats`],
    ['peak memory', r.peak_rss_gb!=null ? fmt(r.peak_rss_gb)+' GB' : '–'], ['GPU utilisation', r.gpu_util_mean_pct!=null ? fmt(r.gpu_util_mean_pct)+' %' : '–'],
    ['GPU energy', r.gpu_energy_j!=null ? fmt(r.gpu_energy_j)+' J' : '–'], ['CPU energy', r.cpu_energy_j!=null ? fmt(r.cpu_energy_j)+' J' : '–'],
    ['cores / GPUs', `${fmt(r.cores)} / ${fmt(r.gpus)}`], ['node', r.hostname], ['data on', r.staged_on==='scratch' ? 'shared scratch (over the local quota)' : r.staged_on==='scratch-fallback' ? 'shared scratch (local disk was full)' : (r.staged_on || 'local disk')], ['CPU', r.cpu_model], ['GPU', r.gpu_model], ['code', r.code_commit], ['valid', r.valid==null ? 'not judged' : r.valid]];
  const st = Object.entries(r.stages||{}).map(([k,v]) => `<span class="chip">${esc(k)} ${esc(fmt(v))}</span>`).join(' ');
  return `<div><b>${title}</b><div class="kv">${kv.map(([k,v]) => `<span class="muted">${k}</span><span>${esc(v==null?'–':v)}</span>`).join('')}</div>${st ? '<div class="small" style="margin-top:6px">stages: '+st+'</div>' : ''}</div>`;
}
function showDetail(p) {
  const c = byId[p.cpu_run], g = byId[p.gpu_run];
  const d = $('#detail'); d.style.display='block';
  d.innerHTML = `<div style="display:flex;justify-content:space-between"><b>${esc(p.task)} · ${esc(p.dataset||'')} ${p.n_src!=null?'· '+fmt(p.n_src)+' sources':''} ${p.beam?'· '+esc(p.beam):''} ${p.image_size!=null?'· '+fmt(p.image_size)+' px':''}</b><button onclick="this.parentNode.parentNode.style.display='none'">close</button></div>
  <p>Speedup <b>${fmt(p.speedup)}×</b> · 1 GPU = <b class="${sign(p.gpu_worth_cores)}">${fmt(p.gpu_worth_cores)}</b> cores</p>
  <div class="grid2">${runCard(c, 'CPU run')}${runCard(g, 'GPU run')}</div>`;
  d.scrollIntoView({behavior:'smooth', block:'nearest'});
}
drawPairs();

// Scaling.
const tasks = uniq(D.runs, 'task'); fillSel('#s-task', tasks);
function axesFor(task) { const s = new Set(); D.runs.filter(r => r.task===task).forEach(r => (r.axes||[]).forEach(a => { if (D.axes[a]) s.add(a); })); return [...s]; }
function setAxes() { const el=$('#s-axis'); el.innerHTML=''; axesFor($('#s-task').value).forEach(a => el.insertAdjacentHTML('beforeend', `<option value="${a}">${esc(D.axes[a].label)}</option>`)); drawScaling(); }
$('#s-task').onchange = setAxes; $('#s-axis').onchange = drawScaling; $('#s-log').onchange = drawScaling;
function drawScaling() {
  if (!window.Plotly) { $('#p-time').innerHTML = '<p class="muted small" style="padding:12px">Charts need internet access (Plotly from a CDN).</p>'; return; }
  const task=$('#s-task').value, axis=$('#s-axis').value; if (!axis) return;
  const col = D.axes[axis].col, cat = col==='beam';
  const pts = D.runs.filter(r => r.task===task && (r.axes||[]).includes(axis) && r[col]!=null);
  const groups = {}; pts.forEach(r => (groups[r.tool+' / '+r.device+(r.variant==='gpu-node' ? ' (CPU mode)' : '')] ||= []).push(r));
  const cs = getComputedStyle(document.documentElement), ink = cs.getPropertyValue('--ink'), line = cs.getPropertyValue('--line');
  const lay = (yt) => ({margin:{t:30,r:10,b:50,l:60}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', font:{color:ink}, legend:{orientation:'h', y:-0.25},
    xaxis:{title:D.axes[axis].label, type: cat ? 'category' : ($('#s-log').checked ? 'log' : 'linear'), gridcolor:line},
    yaxis:{title:yt, type:$('#s-log').checked ? 'log' : 'linear', gridcolor:line}});
  const tr = Object.entries(groups).map(([k, rs]) => { rs.sort((a,b) => a[col]>b[col]?1:-1);
    return {x: rs.map(r => r[col]), y: rs.map(r => r.wall_s), name: k, mode:'lines+markers', line:{dash: (k.endsWith('cpu') || k.endsWith('(CPU mode)')) ? 'dot' : 'solid'},
            text: rs.map(r => r.run_id), hovertemplate:'%{x}: %{y:.3g} s<br>%{text}<extra>'+k+'</extra>'}; });
  Plotly.react('p-time', tr, {...lay('wall time [s]'), title:{text:'Wall time', font:{size:14}}}, {responsive:true, displaylogo:false});
  const pr = (mode==='same' ? D.pairs : D.best).filter(p => p.task===task);
  const sp = {}; pr.forEach(p => { const run = byId[p.gpu_run]; if (!run || !(run.axes||[]).includes(axis) || p[col]==null && run[col]==null) return;
    const k = mode==='same' ? p.tool : 'fastest tools'; (sp[k] ||= []).push({x: p[col]!=null ? p[col] : run[col], y: p.speedup}); });
  const st = Object.entries(sp).map(([k, a]) => { a.sort((u,v) => u.x>v.x?1:-1); return {x:a.map(p=>p.x), y:a.map(p=>p.y), name:k, mode:'lines+markers'}; });
  Plotly.react('p-speed', st, {...lay('speedup (CPU / GPU)'), title:{text:'Speedup', font:{size:14}},
    shapes:[{type:'line', xref:'paper', x0:0, x1:1, y0:1, y1:1, line:{dash:'dash', color:cs.getPropertyValue('--muted')}}]}, {responsive:true, displaylogo:false});
}
setAxes();

// Same host; not done; versions.
if ((D.host||[]).length) table('#hc', ['task','dataset','image_size','tool','node','mode','wall_s','int_deconvolution_s','int_invert_s','int_predict_s','int_psf_s','cpu_model'], D.host,
  {wall_s:'wall [s]', int_deconvolution_s:'deconvolution [s]', int_invert_s:'invert [s]', int_predict_s:'predict [s]', int_psf_s:'psf [s]', cpu_model:'CPU'});
else { $('#host').style.display='none'; $('#host-link').style.display='none'; }
table('#nd', ['run_id','run','state','reason'], D.not_done);
table('#vt', ['tool','version','kind','source','images'], D.versions.tools || []);
table('#vi', ['image','target','revision','cflags','cuda_arch'], D.versions.images || [], {revision:'built from'});
if (D.versions.code && D.versions.code.length) $('#vcode').innerHTML = 'Benchmark code: <code>' + esc(D.versions.code.join(', ')) + '</code>';
</script>
</body>
</html>
"""
