from __future__ import annotations

import json

import numpy as np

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
    from sksgpu.analysis.aggregate import add_cost

    recs = _records()
    for r in recs:
        r["allocated_cpus"] = 32
        r["allocated_gpus"] = 1 if r["device"] == "gpu" else 0
    pts = add_cost(points_frame(runs_frame(recs)), {"cpu": 1.0, "gpu": 6.0})
    assert len(pts) == 8
    assert set(pts.loc[pts.device == "cpu", "billing_units"]) == {32.0}
    assert set(pts.loc[pts.device == "gpu", "billing_units"]) == {38.0}
    sp = speedup_table(pts)
    assert np.allclose(sp["speedup"], 10 / 1.01, rtol=0.02)
    # Cost speedup = wall speedup x (32 / 38).
    assert np.allclose(sp["cost_speedup"], sp["speedup"] * 32 / 38, rtol=1e-9)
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
    df = project(models, sc, base, {"AA2": 68, "AA*": 307}, {"cpu": 32.0, "gpu": 38.0})
    assert {"cpu_alloc_units", "gpu_alloc_units", "cost_speedup"} <= set(df.columns)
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
