"""MS-level checks with a tiny hand-built Measurement Set (needs python-casacore)."""

from __future__ import annotations

import numpy as np
import pytest

from sksgpu.datasets import Dataset
from sksgpu.simulate import check_ms, corrupt_ms, expected_element_offsets_itrf
from sksgpu.telescope import ArrayModel, Station

from .conftest import needs_casacore

pytestmark = needs_casacore

SITE = np.array([-2565044.43, 5085763.70, -2861062.44])


def _model():
    rng = np.random.default_rng(0)
    stations = []
    for i in range(3):
        el = np.column_stack([rng.uniform(-10, 10, 8), rng.uniform(-10, 10, 8), np.zeros(8)])
        stations.append(Station(f"S{i}", f"S{i}", [100.0 * i, 50.0 * i, 0.0], 0.0, el, list(range(8))))
    return ArrayModel("mini", SITE.tolist(), stations)


def _make_ms(path, model, n_time=4, n_chan=2, wrong_offsets=False):
    from casacore.tables import default_ms, default_ms_subtable, makearrcoldesc, maketabdesc, table

    desc = maketabdesc([makearrcoldesc("DATA", 0j, valuetype="complex", shape=[n_chan, 4])])
    ms = default_ms(str(path), desc)
    n_st = model.n_station
    bl = [(a, b) for a in range(n_st) for b in range(a + 1, n_st)]
    ms.addrows(n_time * len(bl))
    times = np.repeat(np.arange(n_time) * 1.0 + 5e9, len(bl))
    ms.putcol("TIME", times)
    ms.putcol("ANTENNA1", np.tile([a for a, _ in bl], n_time))
    ms.putcol("ANTENNA2", np.tile([b for _, b in bl], n_time))
    nrow = n_time * len(bl)
    ms.putcol("DATA", np.ones((nrow, n_chan, 4), np.complex64) * np.array([1, 0, 0, 1], np.complex64))
    ms.putcol("FLAG", np.zeros((nrow, n_chan, 4), bool))
    rng = np.random.default_rng(1)
    ms.putcol("UVW", rng.uniform(-500, 500, (nrow, 3)))
    ms.close()
    with table(f"{path}/ANTENNA", readonly=False, ack=False) as t:
        t.addrows(n_st)
        t.putcol("POSITION", np.array([SITE + [10.0 * i, 0, 0] for i in range(n_st)]))
    with table(f"{path}/SPECTRAL_WINDOW", readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell("NUM_CHAN", 0, n_chan)
        t.putcell("CHAN_FREQ", 0, np.array([150e6 + 1e4 * k for k in range(n_chan)]))
    with table(f"{path}/POLARIZATION", readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell("NUM_CORR", 0, 4)
    with table(f"{path}/OBSERVATION", readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell("TELESCOPE_NAME", 0, "OSKAR")
    # PHASED_ARRAY as OSKAR/EveryBeam lay it out.
    pdesc = maketabdesc(
        [
            makearrcoldesc("ELEMENT_OFFSET", 0.0, ndim=2),
            makearrcoldesc("COORDINATE_AXES", 0.0, shape=[3, 3]),
        ]
    )
    pa = table(f"{path}/PHASED_ARRAY", pdesc, nrow=n_st, ack=False)
    with table(f"{path}/ANTENNA", ack=False) as t:
        pos = t.getcol("POSITION")
    for i, st in enumerate(model.stations):
        off = expected_element_offsets_itrf(pos[i], st.elements_enu_m)
        if wrong_offsets:
            off = off * 1.5
        pa.putcell("ELEMENT_OFFSET", i, off)
        from sksgpu.simulate import enu_to_ecef_matrix
        from sksgpu.telescope import itrf_to_geodetic

        lon, lat, _ = itrf_to_geodetic(list(pos[i]))
        pa.putcell("COORDINATE_AXES", i, enu_to_ecef_matrix(lon, lat))
    pa.close()
    with table(str(path), readonly=False, ack=False) as t:
        t.putkeyword("PHASED_ARRAY", f"Table: {path}/PHASED_ARRAY")
    _ = default_ms_subtable  # imported to make sure the casacore API is present


def test_check_ms_good_and_fix(tmp_path):
    model = _model()
    ms = tmp_path / "mini.ms"
    _make_ms(ms, model, wrong_offsets=True)
    ds = Dataset("mini", 3, 3, 100.0, 2, 4, 1e4, 1.0, 150e6, 1, 1, 0, 0)
    rep = check_ms(ms, model, ds)
    assert not rep["ok"] and any("ELEMENT_OFFSET" in p for p in rep["problems"])
    rep = check_ms(ms, model, ds, fix=True)
    rep2 = check_ms(ms, model, ds)
    assert rep2["ok"], rep2["problems"]
    assert rep2["element_offset_max_err_m"] < 1e-6


def test_check_ms_catches_wrong_sizes(tmp_path):
    model = _model()
    ms = tmp_path / "mini.ms"
    _make_ms(ms, model)
    ds = Dataset("mini", 3, 3, 100.0, 5, 4, 1e4, 1.0, 150e6, 1, 1, 0, 0)
    rep = check_ms(ms, model, ds)
    assert any("channels" in p for p in rep["problems"])


def test_corrupt_ms_and_truth(tmp_path):
    from casacore.tables import table

    model = _model()
    ms = tmp_path / "mini.ms"
    _make_ms(ms, model)
    corr = {
        "seed": 1,
        "gain_amp_sigma": 0.1,
        "gain_phase_sigma_deg": 20,
        "leakage_sigma": 0,
        "solution_interval_timesteps": 2,
        "noise_rms_jy": 0,
    }
    info = corrupt_ms(ms, corr, tmp_path / "g.npz")
    assert info["n_block"] == 2
    g = np.load(tmp_path / "g.npz")["gains"]
    with table(str(ms), ack=False) as t:
        d = t.getcol("DATA")
        a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
    # Unpolarised unit source: XX = g_p,x conj(g_q,x).
    np.testing.assert_allclose(d[0, 0, 0], g[0, a1[0], 0, 0] * np.conj(g[0, a2[0], 0, 0]), rtol=1e-5)


def test_kernel_loader(tmp_path):
    from sksgpu.kernels import load_ms

    model = _model()
    ms = tmp_path / "mini.ms"
    _make_ms(ms, model)
    uvw, freq, vis, wgt = load_ms(str(ms))
    assert vis.shape == (12, 2) and freq.shape == (2,) and wgt.shape == vis.shape


@pytest.mark.skipif(__import__("importlib").util.find_spec("ducc0") is None, reason="needs ducc0")
def test_kernel_ducc0_runs(tmp_path):
    from sksgpu.kernels import main

    model = _model()
    ms = tmp_path / "mini.ms"
    _make_ms(ms, model)
    assert (
        main(["--ms", str(ms), "--impl", "ducc0", "--size", "64", "--scale-arcsec", "60", "--repeats", "1"])
        == 0
    )


def test_model_check_per_baseline_type(tmp_path):
    import shutil

    from casacore.tables import table

    from sksgpu.validate import check_model, substation_mask

    rng = np.random.default_rng(0)
    stations = []
    for i, n in enumerate((8, 8, 4)):  # the last is a "substation": fewer elements
        el = np.column_stack([rng.uniform(-10, 10, n), rng.uniform(-10, 10, n), np.zeros(n)])
        stations.append(Station(f"S{i}", f"S{i}", [100.0 * i, 50.0 * i, 0.0], 0.0, el, list(range(n))))
    model = ArrayModel("mini", SITE.tolist(), stations)
    ms = tmp_path / "data.ms"
    _make_ms(ms, model, n_time=8)
    with table(str(ms), readonly=False, ack=False) as t:  # a model with some structure
        d = t.getcol("DATA")
        t.putcol("DATA", d * np.exp(1j * rng.uniform(-3, 3, d.shape[:2]))[..., None].astype(np.complex64))
    shutil.copytree(ms, tmp_path / "model.ms")  # the true model, before the gains
    corrupt_ms(ms, {"seed": 3, "gain_amp_sigma": 0.1, "gain_phase_sigma_deg": 30.0,
                    "solution_interval_timesteps": 8}, tmp_path / "gains.npz")  # fmt: skip
    assert list(substation_mask(ms)) == [False, False, True]
    spec = {"data": str(ms), "model": str(tmp_path / "model.ms"), "truth": str(tmp_path / "gains.npz")}
    good = check_model(spec, {})
    assert good["ok"] and good["full-sub"]["XX"]["phase_err_median_deg"] < 0.01 and "sub-sub" not in good
    assert good["full-sub"]["XY"]["diff_rel_median"] < 1e-6
    # A model 14 degrees off on the baselines to the substation, as DP3 looked in the smoke test.
    with table(str(tmp_path / "model.ms"), readonly=False, ack=False) as t:
        m, a1, a2 = t.getcol("DATA"), t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
        sub = (a1 == 2) | (a2 == 2)
        m[sub] *= np.exp(1j * np.deg2rad(14.0)).astype(np.complex64)
        t.putcol("DATA", m)
    bad = check_model(spec, {})
    assert not bad["ok"] and bad["full-full"]["XX"]["phase_err_median_deg"] < 0.01
    assert abs(bad["full-sub"]["XX"]["phase_mean_deg"] - 14.0) < 0.1
    assert abs(bad["full-sub"]["YY"]["phase_mean_deg"] - 14.0) < 0.1
    # A cross-hand difference alone (XY 5% of the parallel hands) also fails.
    with table(str(tmp_path / "model.ms"), readonly=False, ack=False) as t:
        m = t.getcol("DATA")
        m[sub] *= np.exp(-1j * np.deg2rad(14.0)).astype(np.complex64)
        m[sub, :, 1] = 0.05 * np.abs(m[sub, :, 0])
        t.putcol("DATA", m)
    cross = check_model(spec, {})
    assert not cross["ok"] and cross["full-sub"]["XX"]["phase_err_median_deg"] < 0.01
    assert abs(cross["full-sub"]["XY"]["diff_rel_median"] - 0.05) < 0.01


def test_data_residual_tells_wrong_from_equivalent_solutions(tmp_path):
    from casacore.tables import table

    from sksgpu.validate import data_residual

    rng = np.random.default_rng(0)
    stations = []
    for i, n in enumerate((8, 8, 8, 4)):
        el = np.column_stack([rng.uniform(-10, 10, n), rng.uniform(-10, 10, n), np.zeros(n)])
        stations.append(Station(f"S{i}", f"S{i}", [100.0 * i, 50.0 * i, 0.0], 0.0, el, list(range(n))))
    model = ArrayModel("mini", SITE.tolist(), stations)
    ms = tmp_path / "data.ms"
    _make_ms(ms, model, n_time=8)
    with table(str(ms), readonly=False, ack=False) as t:  # a polarised model, like a beam's
        d = t.getcol("DATA")
        shape = d.shape[:2]
        d = (rng.standard_normal((*shape, 4)) + 1j * rng.standard_normal((*shape, 4))).astype(np.complex64)
        t.putcol("DATA", d)
    corrupt_ms(ms, {"seed": 3, "gain_amp_sigma": 0.1, "gain_phase_sigma_deg": 30.0, "leakage_sigma": 0.02,
                    "solution_interval_timesteps": 8}, tmp_path / "gains.npz")  # fmt: skip
    truth = np.load(tmp_path / "gains.npz")["gains"]
    exact = data_residual(truth, ms, tmp_path / "gains.npz")
    assert exact["orientation"] == "direct" and exact["all"] < 1e-5
    # A common phase on every station cancels in G_p V G_q^H: an equivalent solution.
    assert data_residual(truth * np.exp(0.7j), ms, tmp_path / "gains.npz")["all"] < 1e-5
    # Inverse-orientation solutions are recognised.
    assert data_residual(np.linalg.inv(truth), ms, tmp_path / "gains.npz")["orientation"] == "inverse"
    # +theta on X and -theta on Y for the stations other than 0 (DP3's pattern): wrong.
    bad = truth.copy()
    bad[:, 1:] = bad[:, 1:] @ np.diag(np.exp([0.24j, -0.24j]))
    res = data_residual(bad, ms, tmp_path / "gains.npz")
    assert res["all"] > 0.05 and res["full-full"] > 0.05


def test_data_residual_judges_only_the_baselines_above_the_uv_cut(tmp_path):
    from casacore.tables import table

    from sksgpu.validate import data_residual

    model = _model()  # 3 stations: baselines 0-1, 0-2, 1-2
    ms = tmp_path / "data.ms"
    _make_ms(ms, model, n_time=8)
    rng = np.random.default_rng(0)
    with table(str(ms), readonly=False, ack=False) as t:
        a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
        uvw = np.zeros((t.nrows(), 3))
        uvw[:, 0] = np.where((a1 == 0) & (a2 == 1), 1000.0, 10.0)  # 0-1 ~500λ, the others ~5λ
        t.putcol("UVW", uvw)
        d = t.getcol("DATA")
        d = (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape)).astype(np.complex64)
        t.putcol("DATA", d)
    gains = tmp_path / "gains.npz"
    corrupt_ms(ms, {"seed": 3, "gain_amp_sigma": 0.1, "gain_phase_sigma_deg": 30.0, "leakage_sigma": 0.02,
                    "solution_interval_timesteps": 8}, gains)  # fmt: skip
    truth = np.load(gains)["gains"]

    def wrong(g, station, sign=1):
        g = g.copy()
        g[:, station] = g[:, station] @ np.diag(np.exp([sign * 0.24j, -sign * 0.24j]))
        return g

    # Station 2 is only on short baselines: wrong there is outside the cut, reported apart.
    res = data_residual(wrong(truth, 2), ms, gains, uv_min_lambda=250.0)
    assert res["all"] < 1e-5 and res["excluded"] > 0.05 and res["uv_min_lambda"] == 250.0
    # Without the cut the same gains fail.
    no_cut = data_residual(wrong(truth, 2), ms, gains)
    assert no_cut["all"] > 0.05 and no_cut["excluded"] is None
    # Station 1 is on the long baseline: wrong there fails with the cut too.
    assert data_residual(wrong(truth, 1), ms, gains, uv_min_lambda=250.0)["all"] > 0.05
    # Per-channel solutions (time, station, chan, 2, 2) are applied channel by channel:
    # errors that cancel in the mean over channels are still errors.
    per_chan = np.stack([truth, truth], axis=2)
    assert data_residual(per_chan, ms, gains, uv_min_lambda=250.0)["all"] < 1e-5
    per_chan = np.stack([wrong(truth, 1), wrong(truth, 1, sign=-1)], axis=2)
    assert data_residual(per_chan, ms, gains, uv_min_lambda=250.0)["all"] > 0.05


def test_data_residual_on_a_sample_of_rows(tmp_path, monkeypatch):
    from casacore.tables import table

    from sksgpu import validate

    ms = tmp_path / "data.ms"
    _make_ms(ms, _model(), n_time=8)
    rng = np.random.default_rng(0)
    with table(str(ms), readonly=False, ack=False) as t:  # a polarised model, like a beam's
        d = t.getcol("DATA")
        t.putcol(
            "DATA", (rng.standard_normal(d.shape) + 1j * rng.standard_normal(d.shape)).astype(np.complex64)
        )
    gains = tmp_path / "gains.npz"
    corrupt_ms(ms, {"seed": 3, "gain_amp_sigma": 0.1, "gain_phase_sigma_deg": 30.0, "leakage_sigma": 0.02,
                    "solution_interval_timesteps": 8}, gains)  # fmt: skip
    truth = np.load(gains)["gains"]
    assert validate.data_residual(truth, ms, gains)["rows_sampled"] == 8 * 3  # every cross-correlation
    # Cap the sample at 10 rows (2 channels): a fixed, sorted subset, the same each time.
    monkeypatch.setattr(validate, "MAX_SAMPLES", 20)
    rows = validate.sample_rows(ms)
    assert len(rows) == 10 and list(rows) == sorted(set(rows))
    assert list(rows) == list(validate.sample_rows(ms))
    bad = truth.copy()
    bad[:, 1:] = bad[:, 1:] @ np.diag(np.exp([0.24j, -0.24j]))  # wrong on every baseline
    exact = validate.data_residual(truth, ms, gains)
    assert exact["rows_sampled"] == 10 and exact["all"] < 1e-5
    assert validate.data_residual(bad, ms, gains)["all"] > 0.05


def test_degridding_drops_data_only_from_its_own_staged_copy(tmp_path, cfg):
    import shutil
    import sys

    from casacore.tables import table

    from sksgpu.runner import RunContext, RunSpec, execute

    archive = tmp_path / "archive.ms"
    _make_ms(archive, _model())
    staged = tmp_path / "staged.ms"
    shutil.copytree(archive, staged)
    spec = RunSpec(
        "degridding", "x", "cpu", {"n": 1}, [sys.executable, "-c", "print(1)"], drop_columns=("DATA",)
    )
    ctx = RunContext(cfg=cfg, results_file=tmp_path / "r.jsonl", log_dir=tmp_path / "logs",
                     work_dir=tmp_path / "work", repeats=1, warmup=0)  # fmt: skip
    # Not a private copy (e.g. staging off, reading the archive): nothing is removed.
    recs = execute(spec, ctx, {"ms": str(archive), "ms_private": ""})
    with table(str(archive), ack=False) as t:
        assert "DATA" in t.colnames()
    assert recs[-1]["staged_without"] is None
    # The run's own staged copy: DATA goes before the timed command; the archive keeps it.
    recs = execute(spec, ctx, {"ms": str(staged), "ms_private": "1"})
    with table(str(staged), ack=False) as t:
        assert "DATA" not in t.colnames() and "UVW" in t.colnames()
    with table(str(archive), ack=False) as t:
        assert "DATA" in t.colnames()
    assert recs[-1]["staged_without"] == ["DATA"]
