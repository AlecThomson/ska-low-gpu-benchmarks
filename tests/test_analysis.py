from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sksgpu.analysis.aggregate import (
    expand_beam_records,
    load_records,
    points_frame,
    runs_frame,
    speedup_table,
)
from sksgpu.analysis.report import write_report
from sksgpu.analysis.scaling import axis_fits, fit_work_model, nnls, power_law, project


def _records():
    """Synthetic calibration records: T = 0.5 + 1e-9 * n_vis * n_src (CPU), 10x faster on GPU."""
    recs = []
    for n_src in (100, 300, 1000):
        for n_bl, arr in ((2278, "aa2"), (6670, "aa2_sub18_s")):
            n_vis = n_bl * 72 * 141
            axes = []
            if arr == "aa2_sub18_s":
                axes.append("n_src")
            if n_src == 1000:
                axes.append("array")
            if arr == "aa2_sub18_s" and n_src == 1000:
                axes = ["reference", "n_src", "array"]
            if not axes:
                continue
            for dev, f in (("cpu", 1.0), ("gpu", 0.1)):
                t = (0.5 + 1e-9 * n_vis * n_src) * f
                for rep in range(3):
                    recs.append(
                        {
                            "run_id": f"{arr}{n_src}{dev}",
                            "task": "calibrate",
                            "tool": "hyperdrive",
                            "device": dev,
                            "variant": "release",
                            "status": "ok",
                            "valid": True,
                            "warmup": False,
                            "repeat": rep,
                            "wall_s": t * (1 + 0.01 * rep),
                            "axes": axes,
                            "params": {
                                "array": arr,
                                "dataset": f"{arr}_ch72_t141",
                                "n_baseline": n_bl,
                                "n_station": 68 if arr == "aa2" else 116,
                                "n_chan": 72,
                                "n_time": 141,
                                "n_vis": n_vis,
                                "n_src": n_src,
                                "beam": "analytic",
                            },
                            "host": {"cpu_model": "X", "gpus": [{"name": "G"}]},
                        }
                    )
    return recs


def test_points_speedups_and_fits():
    from sksgpu.analysis.aggregate import add_allocation

    recs = _records()
    for r in recs:
        r["allocated_cpus"] = 32
        r["allocated_gpus"] = 1 if r["device"] == "gpu" else 0
    pts = add_allocation(points_frame(runs_frame(recs)))
    assert len(pts) == 8
    assert set(pts.loc[pts.device == "cpu", "gpus"]) == {0.0} and set(
        pts.loc[pts.device == "gpu", "gpus"]
    ) == {1.0}
    assert np.allclose(pts["core_hours"], pts["wall_s"] / 3600 * 32)
    sp = speedup_table(pts)
    assert np.allclose(sp["speedup"], 10 / 1.01, rtol=0.02)
    # No price: the break-even GPU price in cores, 32 x (speedup - 1) with equal cores.
    assert np.allclose(sp["gpu_worth_cores"], 32 * (sp["speedup"] - 1), rtol=1e-9)
    assert "cost_speedup" not in sp
    fits = axis_fits(pts)
    slope = fits[(fits.axis == "n_src") & (fits.device == "cpu")]["slope"].iloc[0]
    assert 0.5 < slope < 1.05


def test_work_model_recovers_law():
    pts = points_frame(runs_frame(_records()))
    grp = pts[(pts.device == "cpu")]
    m = fit_work_model("calibrate", grp)
    assert m.rel_rms < 0.05
    p = {"n_vis": 1e8, "n_src": 3000}
    assert abs(m.predict(p) - (0.5 + 1e-9 * 1e8 * 3000)) / (1e-9 * 1e8 * 3000) < 0.05


def test_nnls_and_power_law():
    A = np.array([[1, 0], [0, 1], [1, 1.0]])
    assert np.all(nnls(A, np.array([1, -1, 0.0])) >= 0)
    a, b = power_law(np.array([1, 2, 4.0]), np.array([3, 12, 48.0]))
    assert abs(b - 2) < 1e-9 and abs(a - 3) < 1e-9


def test_projection_runs():
    pts = points_frame(runs_frame(_records()))
    from sksgpu.analysis.scaling import fit_all

    models = fit_all(pts)
    base = {
        "n_station": 116,
        "n_baseline": 6670,
        "n_chan": 72,
        "n_time": 16954,
        "n_vis": 6670 * 72 * 16954,
        "n_src": 3000,
        "beam": "analytic",
    }
    sc = {"repeats": {"n_subbands": 2, "calibrate": 3}}
    df = project(models, sc, base, {"AA2": 68, "AA*": 307}, {"cpu": (32.0, 0.0), "gpu": (32.0, 1.0)})
    assert {"cpu_core_hours", "gpu_core_hours", "gpu_gpu_hours", "gpu_worth_cores"} <= set(df.columns)
    assert set(df["array"]) == {"AA2", "AA*"}
    row = df[df.array == "AA2"].iloc[0]
    assert row["speedup"] > 5
    assert df[df.array == "AA*"].iloc[0]["cpu_hours"] > row["cpu_hours"]


def test_beam_json_expansion():
    rec = {
        "run_id": "b",
        "task": "beam",
        "device": "cpu",
        "status": "ok",
        "params": {"n_dir": 1000},
        "json": {
            "hyperbeam_cpu_all": {"element/ska-low-analytic": {"median": 0.01, "n": 1000}},
            "hyperbeam_cpu_1": {"element/ska-low-analytic": {"median": 0.05, "n": 1000}},
            "everybeam": {
                "element/ska-low-analytic": {"median": 0.2, "n": 1000},
                "station_call_overhead_per_dir": 1e-5,
            },
            "hyperbeam_gpu": {"results": {"element/ska-low-analytic": {"median": 0.001, "n": 1000}}},
        },
    }
    rows = expand_beam_records(rec)
    assert {(r["tool"], r["device"]) for r in rows} == {
        ("hyperbeam", "cpu"),
        ("hyperbeam-1thread", "cpu"),
        ("everybeam-1thread", "cpu"),
    }
    assert all(r["params"]["beam"] == "analytic" for r in rows)


def test_write_report(tmp_path, cfg, env_dirs, monkeypatch):
    res = tmp_path / "res"
    res.mkdir()
    (res / "results-all-0of1.jsonl").write_text("\n".join(json.dumps(r) for r in _records()))
    # Scenario parameters need array summaries; give the projection an empty scenario list here.
    cfg2 = cfg.with_overrides({"projection": {"scenarios": {}}})
    out = write_report(cfg2, "T", res, tmp_path / "out")
    text = out.read_text()
    assert "CPU vs GPU at identical parameters" in text
    assert "Runtime [s] vs n_src" in text
    assert (tmp_path / "out" / "points.csv").exists()
    assert len(load_records(res)) == len(_records())
    # Only the planned runs: the rest are left out and counted.
    keep = {_records()[0]["run_id"]}
    out = write_report(cfg2, "T", res, tmp_path / "out2", planned=keep)
    pts = pd.read_csv(tmp_path / "out2" / "runs.csv")
    assert set(pts["run_id"]) == keep
    assert "no longer in tier T's plan" in out.read_text()


def test_versions_section_lists_what_was_built():
    from sksgpu.analysis.report import versions_section

    sha = "b44a22751c0b58d180debea120c9b0018947143e"
    recs = [
        {"build": {"image": "astron", "target": "cpu", "revision": "abc1234", "cflags": "-O3 -march=znver3",
                   "refs": {"dp3": sha, "wsclean": "v3.8"}}, "code_commit": "c0de"},
        {"build": {"image": "astron", "target": "gpu", "revision": "abc1234", "cuda_arch": "90",
                   "refs": {"dp3": sha, "wsclean": "v3.8"}}, "code_commit": "c0de"},
    ]  # fmt: skip
    text = versions_section(recs)
    assert f"| dp3 | `{sha}` | commit | https://git.astron.nl/RD/DP3 | astron-cpu, astron-gpu |" in text
    assert "| wsclean | `v3.8` | tag/release | https://gitlab.com/aroffringa/wsclean |" in text
    assert "| astron | gpu | `abc1234` |" in text and "Benchmark code: `c0de`." in text
    assert "No image build records" in versions_section([{}])


def _pts(rows):
    import pandas as pd

    from sksgpu.analysis.aggregate import add_allocation

    df = pd.DataFrame(
        [
            {"task": t, "tool": tool, "device": dev, "variant": "release", "dataset": ds, "n_src": 10,
             "wall_s": w, "allocated_cpus": 32, "allocated_gpus": 1 if dev == "gpu" else 0}
            for t, tool, dev, ds, w in rows
        ]
    )  # fmt: skip
    return add_allocation(df)


def test_best_per_device_picks_the_fastest_tool_on_each():
    from sksgpu.analysis.aggregate import best_speedup_table

    pts = _pts([
        ("calibrate", "dp3", "cpu", "d1", 100.0),
        ("calibrate", "hyperdrive", "cpu", "d1", 50.0),
        ("calibrate", "hyperdrive", "gpu", "d1", 5.0),
        ("calibrate", "hyperdrive-everybeam", "gpu", "d1", 40.0),
        ("calibrate", "dp3", "cpu", "d2", 80.0),  # no GPU run on d2: no pair
    ])  # fmt: skip
    best = best_speedup_table(pts)
    assert len(best) == 1
    r = best.iloc[0]
    assert (r.cpu_tool, r.cpu_s, r.gpu_tool, r.gpu_s) == ("hyperdrive", 50.0, "hyperdrive", 5.0)
    assert r.speedup == 10.0
    # w* = (cpu_s x cpu_cores - gpu_s x gpu_cores) / (gpu_s x gpus) = (1600 - 160) / 5.
    assert r.gpu_worth_cores == (50 * 32 - 5 * 32) / 5


def test_host_control_runs_are_not_gpu_results_but_fill_the_host_table():
    from sksgpu.analysis.aggregate import best_speedup_table, host_control_table, speedup_table

    pts = _pts([
        ("clean", "wsclean-idg", "cpu", "d1", 200.0),
        ("clean", "wsclean-idg", "gpu", "d1", 350.0),
        ("clean", "wsclean-idg", "gpu", "d1", 300.0),  # CPU IDG on a GPU node (below)
        ("clean", "wsclean-wgridder", "cpu", "d1", 250.0),
        ("calibrate", "hyperdrive", "cpu", "d1", 100.0),
        ("calibrate", "hyperdrive", "gpu", "d1", 10.0),
    ])  # fmt: skip
    pts.loc[2, "variant"] = "gpu-node"
    pts["int_deconvolution_s"] = [130.0, 220.0, 215.0, 135.0, None, None]
    best = best_speedup_table(pts)
    clean = best[best["task"] == "clean"].iloc[0]
    assert (clean.gpu_tool, clean.gpu_s) == ("wsclean-idg", 350.0)  # never the CPU tool on a GPU node
    speed = speedup_table(pts)
    assert set(speed[speed["task"] == "clean"]["variant"]) == {"release"} and len(speed) == 2
    host = host_control_table(pts)
    assert set(host["task"]) == {"clean"}
    got = {(r.tool, r.node, r.mode): (r.wall_s, r.int_deconvolution_s) for r in host.itertuples()}
    assert got == {
        ("wsclean-idg", "CPU node", "CPU tool"): (200.0, 130.0),
        ("wsclean-idg", "GPU node", "GPU tool"): (350.0, 220.0),
        ("wsclean-idg", "GPU node", "CPU tool"): (300.0, 215.0),
        ("wsclean-wgridder", "CPU node", "CPU tool"): (250.0, 135.0),
    }
    assert host_control_table(pts[pts["variant"] == "release"]).empty


def test_headline_section_reports_medians_and_flags_low_break_even():
    from sksgpu.analysis.aggregate import best_speedup_table, speedup_table
    from sksgpu.analysis.report import headline_section, plain_break_even

    pts = _pts([
        ("calibrate", "hyperdrive", "cpu", "d1", 180.0),
        ("calibrate", "hyperdrive", "gpu", "d1", 20.0),  # 9x: w* = 256
        ("calibrate", "hyperdrive-everybeam", "cpu", "d1", 520.0),
        ("calibrate", "hyperdrive-everybeam", "gpu", "d1", 400.0),  # 1.3x: w* = 9.6
    ])  # fmt: skip
    speed, best = speedup_table(pts), best_speedup_table(pts)
    text = headline_section(speed, best)
    assert "## Headline numbers" in text
    # Same-tool: 2 pairs, median speedup (9 + 1.3) / 2, median w* (256 + 9.6) / 2.
    assert "| calibrate | 2 | 5.15 | 133 | 1 | 9 | 256 |" in text
    assert "| calibrate | hyperdrive-everybeam (same tool) | 1 | 1.3 | 9.6 | 9.6 |" in text
    assert "hyperdrive (same tool)" not in text  # w* = 256: not flagged
    assert "the same 32 cores" in plain_break_even(speed) and "free GPU" in plain_break_even(speed)
    assert "No CPU/GPU pairs yet" in headline_section(speed.iloc[0:0], best.iloc[0:0])


def _dashboard_json(path):
    import re

    text = path.read_text()
    blob = re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S).group(1)
    return text, json.loads(blob.replace("<\\/", "</"))


def test_report_writes_a_dashboard(tmp_path, cfg, env_dirs):
    from sksgpu.analysis.aggregate import add_allocation, best_speedup_table

    recs = _records()
    for r in recs:
        r["allocated_cpus"] = 32
        r["allocated_gpus"] = 1 if r["device"] == "gpu" else 0
    res = tmp_path / "res"
    res.mkdir()
    (res / "results-all-0of1.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    cfg2 = cfg.with_overrides({"projection": {"scenarios": {}}})
    not_done = [
        {"run_id": "x1", "run": "calibrate/dp3/cpu", "state": "final", "reason": "timed out after 23.0 h"}
    ]
    write_report(cfg2, "T", res, tmp_path / "out", not_done=not_done)
    text, data = _dashboard_json(tmp_path / "out" / "dashboard.html")
    # The page: every section, and the data it draws from (valid JSON: no NaN).
    for section in ('id="headline"', 'id="scaling"', 'id="explorer"', 'id="notdone"', 'id="versions"'):
        assert section in text
    assert "NaN" not in text.split('<script id="data"')[1].split("</script>")[0]
    pts = add_allocation(points_frame(runs_frame(recs)))
    assert len(data["pairs"]) == len(speedup_table(pts)) and len(data["best"]) == len(best_speedup_table(pts))
    # Each pair names its two runs, and both are in the page for the details panel.
    ids = {r["run_id"] for r in data["runs"]}
    assert all(p["cpu_run"] in ids and p["gpu_run"] in ids for p in data["pairs"])
    card = data["headline"]["cards"][0]
    assert card["task"] == "calibrate" and card["best_speedup"] > 5 and card["top"]["gpu_tool"]
    assert data["not_done"] == not_done and data["environment"][0]["cores"] == 32
    # What each task and dataset is.
    task = {t["task"]: t for t in data["tasks"]}["calibrate"]
    assert "gain calibration" in task["what"] and task["cpu_tools"] and task["gpu_tools"]
    ds = {d["dataset"]: d for d in data["datasets"]}
    assert ds and all(d["n_station"] for d in ds.values())
    assert "w*" not in text and "GPU worth" in text


def test_beam_rows_carry_their_allocation():
    from sksgpu.analysis.aggregate import expand_beam_records

    results = {"station/analytic": {"median": 0.1, "n": 100}}
    rec = {"run_id": "b", "task": "beam", "device": "gpu", "allocated_cpus": 32, "allocated_gpus": 1,
           "json": {"hyperbeam_gpu": {"results": results}}}  # fmt: skip
    (row,) = expand_beam_records(rec)
    assert row["allocated_cpus"] == 32 and row["allocated_gpus"] == 1  # so "GPU worth" can be worked out
