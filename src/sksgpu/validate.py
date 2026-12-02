"""Correctness gates: a timing only counts if the output is right.

Per-run checks (run right after a run's last repeat, by the runner):
    exists          the expected outputs exist and are non-empty
    gains_vs_truth  calibration solutions against the simulated gains

Cross-run checks (``sksgpu validate``, after a tier has run) compare outputs of
different tools at the same parameters:
    images          dirty images from different gridders
    model_vis       model visibilities from different predict tools

Thresholds live in the spec dicts the task modules attach, so they're visible
next to the run definition. The gains and cross-tool comparisons handle gauge
and convention differences conservatively (amplitudes, and phases relative to
a reference station); confirm them on the smoke test before trusting the
thresholds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _fmt(path: str, values: dict) -> Path:
    return Path(path.format_map(values))


def check_exists(spec: dict, values: dict) -> dict:
    missing = []
    for p in spec.get("paths", []):
        path = _fmt(p, values)
        if not path.exists() or (path.is_file() and path.stat().st_size == 0):
            missing.append(str(path))
    return {"ok": not missing, "missing": missing}


# ---------------------------------------------------------------------------
# Calibration solutions
# ---------------------------------------------------------------------------
def read_hyperdrive_solutions(path: Path) -> np.ndarray:
    """hyperdrive FITS solutions -> complex (timeblock, station, chan, 2, 2)."""
    from astropy.io import fits

    with fits.open(path) as hdul:
        data = np.asarray(hdul["SOLUTIONS"].data, dtype=float)  # (tb, tile, chan, 8)
    j = data[..., 0::2] + 1j * data[..., 1::2]
    return j.reshape(*j.shape[:-1], 2, 2)


def read_dp3_h5parm(path: Path) -> np.ndarray:
    """DP3 h5parm (amplitude000/phase000, fulljones) -> complex (time, station, chan, 2, 2)."""
    import h5py

    with h5py.File(path, "r") as h:
        sol = h["sol000"]
        amp = np.asarray(sol["amplitude000/val"])
        ph = np.asarray(sol["phase000/val"])
        axes = sol["amplitude000/val"].attrs["AXES"]
        axes = axes.decode() if isinstance(axes, bytes) else str(axes)
    names = axes.split(",")
    g = amp * np.exp(1j * ph)
    # Reorder to (time, ant, freq, pol[, dir]) and drop a direction axis.
    order = [names.index(a) for a in ("time", "ant", "freq", "pol")]
    if "dir" in names:
        g = np.take(g, 0, axis=names.index("dir"))
        names = [n for n in names if n != "dir"]
        order = [names.index(a) for a in ("time", "ant", "freq", "pol")]
    g = np.transpose(g, order)
    npol = g.shape[-1]
    out = np.zeros(g.shape[:3] + (2, 2), dtype=complex)
    if npol == 4:
        out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = (g[..., k] for k in range(4))
    elif npol == 2:
        out[..., 0, 0], out[..., 1, 1] = g[..., 0], g[..., 1]
    else:
        out[..., 0, 0] = out[..., 1, 1] = g[..., 0]
    return out


def gain_errors(est: np.ndarray, truth: np.ndarray, ref: int = 0) -> dict:
    """Compare diagonal gains, gauge-fixed to a reference station.

    est, truth: (block, station, [chan,] 2, 2). Estimated solutions are averaged
    over channels and over the blocks that map to each truth block. Tools write
    either the gains or their inverse, so both are tried and the closer is
    reported (by the median complex error). The conjugated forms are compared
    too, but only as a diagnostic (``orientations``): a tool whose solutions
    match only when conjugated has a phase-sign bug, so they don't pass.
    ``per_station`` gives the median amplitude and phase error of each station.
    """
    if est.ndim == 5:
        est = np.nanmean(est, axis=2)
    nb = min(len(est), len(truth))
    est, truth = est[:nb], truth[:nb]
    d_true = np.stack([truth[..., 0, 0], truth[..., 1, 1]], axis=-1)
    r_true = d_true / d_true[:, ref : ref + 1]
    results = {}
    for label, cand in (
        ("direct", est),
        ("inverse", _inv(est)),
        ("conjugate", np.conj(est)),
        ("inverse-conjugate", np.conj(_inv(est))),
    ):
        d_est = np.stack([cand[..., 0, 0], cand[..., 1, 1]], axis=-1)
        r_est = d_est / d_est[:, ref : ref + 1]
        with np.errstate(all="ignore"):
            ratio = r_est / r_true
            amp = np.abs(np.abs(ratio) - 1)
            ph = np.abs(np.angle(ratio, deg=True))
            cplx = np.abs(ratio - 1)
        results[label] = {
            "amp_err_median": float(np.nanmedian(amp)),
            "phase_err_median_deg": float(np.nanmedian(ph)),
            "complex_err_median": float(np.nanmedian(cplx)),
            "per_station": [
                [round(float(np.nanmedian(amp[:, i])), 4), round(float(np.nanmedian(ph[:, i])), 2)]
                for i in range(amp.shape[1])
            ],
            # [station][pol: X, Y] -> [amplitude error, signed phase error in degrees]
            "per_station_pol": [
                [
                    [
                        round(float(np.nanmedian(amp[:, i, k])), 4),
                        round(float(np.nanmedian(np.angle(ratio[:, i, k], deg=True))), 2),
                    ]
                    for k in range(2)
                ]
                for i in range(amp.shape[1])
            ],  # fmt: skip
        }

    def score(lbl):
        v = results[lbl]["complex_err_median"]
        return v if np.isfinite(v) else np.inf

    label = min(("direct", "inverse"), key=score)
    best_any = min(results, key=score)
    out = {"orientation": label, **{k: v for k, v in results[label].items()}}
    out["orientations"] = {
        k: [round(v["amp_err_median"], 4), round(v["phase_err_median_deg"], 2)] for k, v in results.items()
    }
    if best_any != label and score(best_any) < 0.5 * score(label):
        out["note"] = f"matches much better as {best_any}: a phase-sign (conjugation) difference"
    return out


def _inv(j: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.linalg.inv(np.nan_to_num(j) + 1e-30 * np.eye(2))


def check_gains(spec: dict, values: dict) -> dict:
    truth_path = _fmt(spec["truth"], values)
    path = _fmt(spec["solutions"], values)
    for what, p in (("true gains", truth_path), ("solutions", path)):
        if not p.exists() or p.stat().st_size == 0:
            return {"ok": False, "error": f"{what} file missing or empty: {p}"}
    truth = np.load(truth_path)["gains"]
    est = read_dp3_h5parm(path) if spec.get("format") == "h5parm" else read_hyperdrive_solutions(path)
    err = gain_errors(est, truth)
    if spec.get("data"):
        # Does the solution reproduce the data from the true model? (the convention-free test)
        try:
            err["data_residual"] = data_residual(
                est, _fmt(spec["data"], values), truth_path, float(spec.get("uv_min_lambda", 0.0))
            )
        except Exception as exc:  # noqa: BLE001 - recorded; the diagonal check still stands
            err["data_residual"] = {"error": repr(exc)}
    if not spec.get("gate", True):
        # Calibrated with a different beam from the simulation's: the gains
        # absorb the difference, so the errors are recorded but not judged.
        return {"ok": None, **err}
    diag_ok = err["amp_err_median"] <= spec.get("max_amp_err", 0.05) and err[
        "phase_err_median_deg"
    ] <= spec.get("max_phase_err_deg", 5.0)
    resid = (err.get("data_residual") or {}).get("all")
    if resid is None:
        return {"ok": bool(diag_ok), **err}  # no data given: the diagonal gains decide
    # With the data: a calibration is right if its gains reproduce the data on the
    # baselines it was given; the diagonal errors are diagnostics.
    ok = resid <= spec.get("max_data_residual", 0.05)
    if ok and not diag_ok:
        err["note"] = "diagonal gains differ from the truth, but the solution reproduces the data"
    return {"ok": bool(ok), **err}


# ---------------------------------------------------------------------------
# Cross-run comparisons
# ---------------------------------------------------------------------------
def compare_images(a: Path, b: Path) -> dict:
    from astropy.io import fits

    ia = np.squeeze(fits.getdata(a)).astype(float)
    ib = np.squeeze(fits.getdata(b)).astype(float)
    if ia.shape != ib.shape:
        return {"ok": False, "error": f"shape {ia.shape} vs {ib.shape}"}
    peak = np.nanmax(np.abs(ia))
    rms_diff = float(np.sqrt(np.nanmean((ia - ib) ** 2)))
    return {"peak": float(peak), "rms_diff": rms_diff, "rel_rms_diff": rms_diff / peak if peak else np.inf}


def compare_model_vis(
    a: Path, col_a: str, b: Path, col_b: str, conj_b: bool = False, max_rows: int = 200_000
) -> dict:
    """Relative difference of two model-visibility columns (same MS layout assumed)."""
    from casacore.tables import table

    with table(str(a), ack=False) as ta, table(str(b), ack=False) as tb:
        n = min(ta.nrows(), tb.nrows(), max_rows)
        va = ta.getcol(col_a, 0, n)
        vb = tb.getcol(col_b, 0, n)
    if conj_b:
        vb = np.conj(vb)
    denom = np.sqrt(np.mean(np.abs(va) ** 2))
    rel = float(np.sqrt(np.mean(np.abs(va - vb) ** 2)) / denom) if denom else np.inf
    return {"rel_rms_diff": rel, "rows": int(n)}


def _rows(ms: Path, column: str = "DATA", rows: np.ndarray | None = None):
    """TIME, ANTENNA1, ANTENNA2 and ``column``, of every row or only ``rows``."""
    from casacore.tables import table

    with table(str(ms), ack=False) as t:
        sel = t.selectrows([int(r) for r in rows]) if rows is not None else t
        return (
            sel.getcol("TIME"),
            sel.getcol("ANTENNA1"),
            sel.getcol("ANTENNA2"),
            sel.getcol(column),
        )


MAX_SAMPLES = 2_000_000  # visibilities (rows x channels) a data residual looks at


def sample_rows(ms: Path, max_samples: int | None = None) -> np.ndarray:
    """Cross-correlation rows to judge a solution on: all of them, or a fixed random
    sample (seeded, sorted) of at most ``max_samples`` / channels rows, spread over
    baselines and time. A median needs no more, and memory stays ~1 GB however big
    the dataset (all of aa2_sub18_all is >100 GB in this arithmetic)."""
    from casacore.tables import table

    with table(str(ms), ack=False) as t:
        cross = np.flatnonzero(t.getcol("ANTENNA1") != t.getcol("ANTENNA2"))
    with table(str(Path(ms) / "SPECTRAL_WINDOW"), ack=False) as spw:
        n_chan = max(1, len(spw.getcell("CHAN_FREQ", 0)))
    n = max(1, (max_samples or MAX_SAMPLES) // n_chan)
    if cross.size <= n:
        return cross
    return np.sort(np.random.default_rng(0).choice(cross, n, replace=False))


def uv_lambda(ms: Path, keep: np.ndarray | None = None) -> np.ndarray:
    """Projected baseline length sqrt(u^2 + v^2) in wavelengths, (rows, chan), as DP3's
    `uvlambdamin` measures it. ``keep`` selects rows (e.g. cross-correlations)."""
    from casacore.tables import table

    with table(str(ms), ack=False) as t:
        uvw = t.getcol("UVW")
    with table(str(Path(ms) / "SPECTRAL_WINDOW"), ack=False) as spw:
        freq = np.asarray(spw.getcell("CHAN_FREQ", 0), dtype=float)
    if keep is not None:
        uvw = uvw[keep]
    return np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * freq[None, :] / 299_792_458.0


def substation_mask(ms: Path) -> np.ndarray:
    """True for stations with fewer elements than the largest (substations), from PHASED_ARRAY."""
    from casacore.tables import table

    with table(str(Path(ms) / "PHASED_ARRAY"), ack=False) as pa:
        n = np.array([max(np.shape(pa.getcell("ELEMENT_OFFSET", i))) for i in range(pa.nrows())])
    return n < n.max()


def true_model(data_ms: Path, truth_path: Path, rows: np.ndarray | None = None):
    """Cross-correlation rows (all, or only ``rows``) of the data and the true model
    V = G_p^-1 D G_q^-H.

    Returns (time, antenna1, antenna2, data as (rows, chan, 2, 2), model likewise)."""
    truth = np.load(truth_path)
    gains, interval, times = truth["gains"], int(truth["interval"]), truth["times"]
    t, a1, a2, d = _rows(data_ms, rows=rows)
    cross = a1 != a2
    t, a1, a2, d = t[cross], a1[cross], a2[cross], d[cross]
    d = d.reshape(*d.shape[:2], 2, 2)
    block = np.clip(np.searchsorted(times, t) // interval, 0, len(gains) - 1)
    gp_inv = np.linalg.inv(gains[block, a1])[:, None]
    gq_inv_h = np.conj(np.swapaxes(np.linalg.inv(gains[block, a2]), -1, -2))[:, None]
    return t, a1, a2, d, gp_inv @ d @ gq_inv_h


def baseline_kinds(data_ms: Path, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    sub = substation_mask(data_ms)
    return np.where(sub[a1] & sub[a2], "sub-sub", np.where(sub[a1] | sub[a2], "full-sub", "full-full"))


def data_residual(est: np.ndarray, data_ms: Path, truth_path: Path, uv_min_lambda: float = 0.0) -> dict:
    """How well solved gains reproduce the data from the true model:
    median |Ĝ_p V Ĝ_q^H - D| / median |D| over all four correlations, for the
    accepted orientations (direct, inverse), on the baselines the tools calibrated
    with (at least ``uv_min_lambda`` long), overall (``all``) and per baseline
    type; the shorter, excluded ones are reported as ``excluded``. The true gains
    give ~0. A solution that differs from the truth but reproduces the data as
    well is an equivalent one (a degeneracy), not a wrong one."""
    rows = sample_rows(data_ms)  # cross-correlations only: true_model keeps them all
    t, a1, a2, d, v = true_model(data_ms, truth_path, rows)
    used = uv_lambda(data_ms, rows) >= uv_min_lambda  # (rows, chan)
    if est.ndim == 5 and est.shape[2] != d.shape[1]:
        est = np.nanmean(est, axis=2)  # solutions over channel blocks: their mean
    elif est.ndim == 4:
        est = est[:, :, None]  # one solution for every channel
    # est is now (time, station, chan or 1, 2, 2): each channel gets its own solution.
    truth = np.load(truth_path)
    interval, times = int(truth["interval"]), truth["times"]
    block = np.clip(np.searchsorted(times, t) // interval, 0, len(est) - 1)
    kind = baseline_kinds(data_ms, a1, a2)
    scale = float(np.nanmedian(np.abs(d)))
    out = {}
    for label, g in (("direct", est), ("inverse", _inv(est))):
        gp = g[block, a1]  # (rows, chan or 1, 2, 2)
        gq_h = np.conj(np.swapaxes(g[block, a2], -1, -2))
        with np.errstate(all="ignore"):
            res = np.abs(gp @ v @ gq_h - d)  # (rows, chan, 2, 2)

        def med(mask, res=res):
            r = res[mask]
            return round(float(np.nanmedian(r)) / scale, 5) if r.size else None

        out[label] = {
            "all": med(used),
            **{k: med(used & (kind == k)[:, None]) for k in np.unique(kind)},
            "excluded": med(~used),
        }
    best = min(
        out,
        key=lambda k: out[k]["all"] if out[k]["all"] is not None and np.isfinite(out[k]["all"]) else np.inf,
    )
    return {"orientation": best, "uv_min_lambda": uv_min_lambda, "rows_sampled": int(len(rows)), **out[best]}


def check_model(spec: dict, values: dict) -> dict:
    """A tool's model visibilities against the truth, per baseline type.

    The data are noiseless and their sky is the model, so the true model is
    V = G_p^-1 D G_q^-H with the simulated gains G. For XX and YY, report the
    median amplitude ratio error and phase difference of model / truth for
    full-full, full-sub and sub-sub baselines (stations with fewer elements
    than the largest are substations)."""
    data_ms, model_ms = _fmt(spec["data"], values), _fmt(spec["model"], values)
    t_d, a1, a2, d, v = true_model(data_ms, _fmt(spec["truth"], values))
    t_m, b1, b2, m = _rows(model_ms)
    # Match rows by (time, antenna1, antenna2): the tool may write them in another order.
    key = {
        (round(float(t), 3), int(p), int(q)): i for i, (t, p, q) in enumerate(zip(t_m, b1, b2, strict=True))
    }
    idx = np.array(
        [key.get((round(float(t), 3), int(p), int(q)), -1) for t, p, q in zip(t_d, a1, a2, strict=True)]
    )
    keep = idx >= 0
    a1, a2, v, m = a1[keep], a2[keep], v[keep], m[idx[keep]]
    mm = m.reshape(*m.shape[:2], 2, 2)
    kind = baseline_kinds(data_ms, a1, a2)
    out, ok = {}, True
    for k in ("full-full", "full-sub", "sub-sub"):
        sel = kind == k
        if not sel.any():
            continue
        vs, ms_ = v[sel], mm[sel]
        res = {"baselines": int(len(np.unique(a1[sel] * 10_000 + a2[sel])))}
        for name, (i, j) in (("XX", (0, 0)), ("YY", (1, 1))):
            tv, tm = vs[..., i, j].ravel(), ms_[..., i, j].ravel()
            good = np.abs(tv) > 1e-6 * np.nanmax(np.abs(tv))
            with np.errstate(all="ignore"):
                r = tm[good] / tv[good]
            amp = float(np.nanmedian(np.abs(np.abs(r) - 1)))
            ph = np.angle(r, deg=True)
            res[name] = {
                "amp_err_median": round(amp, 4),
                "phase_err_median_deg": round(float(np.nanmedian(np.abs(ph))), 2),
                "phase_mean_deg": round(float(np.nanmean(ph)), 2),
            }
            ok &= amp <= spec.get("max_amp_err", 0.02) and res[name]["phase_err_median_deg"] <= spec.get(
                "max_phase_err_deg", 2.0
            )
        # Cross-hands are small: their difference relative to the parallel hands' amplitude.
        par = 0.5 * (np.abs(vs[..., 0, 0]) + np.abs(vs[..., 1, 1]))
        for name, (i, j) in (("XY", (0, 1)), ("YX", (1, 0))):
            with np.errstate(all="ignore"):
                rel = np.abs(ms_[..., i, j] - vs[..., i, j]) / par
                size = np.abs(vs[..., i, j]) / par
            res[name] = {
                "diff_rel_median": round(float(np.nanmedian(rel)), 4),
                "true_rel_median": round(float(np.nanmedian(size)), 4),
            }
            ok &= res[name]["diff_rel_median"] <= spec.get("max_cross_rel", 0.02)
        out[k] = res
    if not spec.get("gate", True):
        return {"ok": None, **out}
    return {"ok": bool(ok), **out}


CHECKS = {"exists": check_exists, "gains_vs_truth": check_gains, "model_vs_truth": check_model}


def run(spec: dict, values: dict) -> dict:
    kind = spec.get("kind", "exists")
    if kind not in CHECKS:
        return {"ok": False, "error": f"unknown check {kind!r}"}
    return CHECKS[kind](spec, values)
