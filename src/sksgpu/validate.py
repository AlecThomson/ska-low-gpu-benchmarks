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
    if not spec.get("gate", True):
        # Calibrated with a different beam from the simulation's: the gains
        # absorb the difference, so the errors are recorded but not judged.
        return {"ok": None, **err}
    ok = err["amp_err_median"] <= spec.get("max_amp_err", 0.05) and err["phase_err_median_deg"] <= spec.get(
        "max_phase_err_deg", 5.0
    )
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


CHECKS = {"exists": check_exists, "gains_vs_truth": check_gains}


def run(spec: dict, values: dict) -> dict:
    kind = spec.get("kind", "exists")
    if kind not in CHECKS:
        return {"ok": False, "error": f"unknown check {kind!r}"}
    return CHECKS[kind](spec, values)
