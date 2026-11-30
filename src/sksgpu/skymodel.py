"""One sky model, written for every tool (OSKAR, DP3/BBS, hyperdrive).

The sky comes from the T-RECS simulation (:mod:`sksgpu.trecs`), from a source
catalogue of your own (e.g. GLEAM-X), or from both: T-RECS supplies the faint
population below the catalogue's completeness limit (:func:`add_faint`). So
that catalogues which can't be shared can still be used, this module:

* only reads the columns named in ``config/skymodel.yaml``;
* never logs, prints or returns catalogue rows. Logs and metadata hold only
  counts, flux totals and a SHA-256 of the catalogue file;
* writes derived sky models only to the work directory (git-ignored).

Spectral model (internal, same as hyperdrive and GLEAM-X):
    S(nu) = S0 (nu/nu0)^alpha exp(q ln(nu/nu0)^2)
DP3's ``LogarithmicSI`` polynomial is in log10, so its second coefficient is
q * ln(10) (see :func:`write_bbs`).
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LN10 = math.log(10.0)


@dataclass
class SkyModel:
    """Structure-of-arrays sky model. Angles in degrees, sizes in arcsec, fluxes in Jy."""

    name: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    flux_jy: np.ndarray
    ref_freq_hz: np.ndarray
    alpha: np.ndarray
    curvature: np.ndarray
    major_arcsec: np.ndarray
    minor_arcsec: np.ndarray
    pa_deg: np.ndarray
    q_jy: np.ndarray
    u_jy: np.ndarray
    v_jy: np.ndarray

    def __len__(self) -> int:
        return int(len(self.ra_deg))

    def take(self, idx) -> SkyModel:
        return SkyModel(**{f.name: np.asarray(getattr(self, f.name))[idx] for f in fields(self)})

    @property
    def is_gaussian(self) -> np.ndarray:
        return self.major_arcsec > 0

    def stats(self) -> dict:
        """Aggregate, non-identifying statistics (safe to log)."""
        return {
            "n_components": len(self),
            "n_gaussian": int(np.count_nonzero(self.is_gaussian)),
            "n_curved": int(np.count_nonzero(self.curvature != 0)),
            "total_flux_jy": float(np.sum(self.flux_jy)),
        }


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _column(table, name: str | None, n: int, default: float = 0.0, scale: float = 1.0) -> np.ndarray:
    if not name:
        return np.full(n, default, dtype=float)
    if name not in table.colnames:
        raise KeyError(
            f"catalogue has no column {name!r} (check config/skymodel.yaml `columns`); "
            f"{len(table.colnames)} columns available"
        )
    col = np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)
    return col * scale


def check_columns(cfg: dict, colnames: list[str]) -> list[str]:
    """Return the configured column names missing from ``colnames`` (schema only, no data)."""
    wanted = [v for v in (cfg.get("columns") or {}).values() if v]
    missing = [c for c in wanted if c not in colnames]
    fit = cfg.get("spectral_fit") or {}
    if fit.get("band_flux_pattern") and not band_columns(colnames, fit):
        missing.append(f"(no columns match spectral_fit.band_flux_pattern {fit['band_flux_pattern']!r})")
    return missing


def band_columns(colnames: list[str], fit: dict) -> dict[float, tuple[str, str | None]]:
    """Sub-band flux columns: {frequency in Hz: (flux column, error column or None)}.

    ``band_flux_pattern`` is a regular expression whose first group is the
    band's frequency in MHz (e.g. ``^Fint(\\d{3})$``); ``band_error_prefix``
    (e.g. ``e_``) names each band's error column.
    """
    import re

    pattern = re.compile(fit["band_flux_pattern"])
    prefix = fit.get("band_error_prefix")
    out = {}
    for c in colnames:
        m = pattern.match(c)
        if m:
            err = f"{prefix}{c}" if prefix and f"{prefix}{c}" in colnames else None
            out[float(m.group(1)) * 1e6] = (c, err)
    return dict(sorted(out.items()))


def fit_spectra(
    table, fit: dict, ref_freq_hz: np.ndarray, default_alpha: float, chunk: int = 200_000
) -> tuple[np.ndarray, np.ndarray, int]:
    """Spectral index (and curvature) per source from sub-band fluxes.

    Weighted least squares of ln S = c + alpha x + q x^2, x = ln(nu / ref_freq),
    with weights (S / sigma)^2 when band errors exist. ``fit: power_law``
    (default) fits alpha only; ``fit: curved`` fits q too. Sources with fewer
    than ``min_bands`` positive fluxes (3, or 4 for curved), or a fit outside
    |alpha| < 5, keep ``default_alpha`` and no curvature. Returns alpha,
    curvature and the number of sources fitted.
    """
    bands = band_columns(list(table.colnames), fit)
    curved = fit.get("fit", "power_law") == "curved"
    n_par = 3 if curved else 2
    min_bands = int(fit.get("min_bands", n_par + 1))
    freqs = np.array(list(bands))
    have_errors = all(e for _, e in bands.values())
    n = len(table)
    alpha = np.full(n, float(default_alpha))
    q = np.zeros(n)
    fitted = 0
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        s = np.column_stack(
            [
                np.ma.filled(np.ma.asarray(table[c][start:stop], dtype=float), np.nan)
                for c, _ in bands.values()
            ]
        )
        if have_errors:
            e = np.column_stack(
                [
                    np.ma.filled(np.ma.asarray(table[e][start:stop], dtype=float), np.nan)
                    for _, e in bands.values()
                ]
            )
            ok = np.isfinite(s) & (s > 0) & np.isfinite(e) & (e > 0)
            # Weights 1/sigma_lnS^2 = (S/sigma)^2, capped so one band can't dominate.
            w = np.where(ok, np.minimum((np.where(ok, s, 1.0) / np.where(ok, e, 1.0)) ** 2, 1e6), 0.0)
        else:
            ok = np.isfinite(s) & (s > 0)
            w = ok.astype(float)
        x = np.log(freqs[None, :] / ref_freq_hz[start:stop, None])
        y = np.log(np.where(ok, s, 1.0))
        basis = [np.ones_like(x), x] + ([x**2] if curved else [])
        a = np.einsum("nb,inb,jnb->nij", w, np.array(basis), np.array(basis))
        b = np.einsum("nb,inb,nb->ni", w, np.array(basis), y)
        a += np.eye(n_par)[None] * 1e-9 * (np.trace(a, axis1=1, axis2=2)[:, None, None] + 1.0)
        sol = np.linalg.solve(a, b[..., None])[..., 0]
        good = (ok.sum(axis=1) >= min_bands) & np.isfinite(sol).all(axis=1) & (np.abs(sol[:, 1]) < 5)
        if curved:
            good &= np.abs(sol[:, 2]) < 5
        alpha[start:stop] = np.where(good, sol[:, 1], alpha[start:stop])
        if curved:
            q[start:stop] = np.where(good, sol[:, 2], 0.0)
        fitted += int(good.sum())
    return alpha, q, fitted


def catalogue_colnames(cfg: dict) -> list[str]:
    """Read only the column names (header) of the catalogue."""
    from astropy.io import fits

    path = Path(cfg["catalogue"])
    if cfg.get("format", "fits") == "fits":
        with fits.open(path, memmap=True) as hdul:
            return list(hdul[cfg.get("hdu", 1)].columns.names)
    from astropy.table import Table

    return list(Table.read(path, format=cfg["format"]).colnames)


def load_catalogue(cfg: dict) -> tuple[SkyModel, dict]:
    """Read the catalogue named in ``cfg`` into a :class:`SkyModel`.

    Returns the sky model and safe metadata (checksum, counts).
    """
    from astropy.table import Table

    path = Path(cfg["catalogue"])
    if "${" in str(path):
        raise FileNotFoundError(f"catalogue path not set ({path}); export SKSGPU_CATALOGUE")
    fmt = cfg.get("format", "fits")
    kwargs = {"hdu": cfg.get("hdu", 1)} if fmt == "fits" else {}
    table = Table.read(path, format=fmt, **kwargs)
    cols = cfg.get("columns") or {}
    units = cfg.get("units") or {}
    n = len(table)

    def col(key, default=0.0, scale=1.0):
        return _column(table, cols.get(key), n, default, scale)

    ref = cols.get("ref_freq_hz")
    sky = SkyModel(
        name=(
            np.asarray(table[cols["name"]]).astype(str)
            if cols.get("name")
            else np.array([f"c{i:07d}" for i in range(n)])
        ),
        ra_deg=col("ra_deg"),
        dec_deg=col("dec_deg"),
        flux_jy=col("flux_jy", scale=units.get("flux", 1.0)),
        ref_freq_hz=(_column(table, ref, n) if ref else np.full(n, float(cfg.get("ref_freq_hz", 200e6)))),
        alpha=col("alpha", default=cfg.get("default_alpha", -0.8)),
        curvature=col("curvature"),
        major_arcsec=col("major_arcsec", scale=units.get("major", 1.0)),
        minor_arcsec=col("minor_arcsec", scale=units.get("minor", 1.0)),
        pa_deg=col("pa_deg"),
        q_jy=col("q_jy"),
        u_jy=col("u_jy"),
        v_jy=col("v_jy"),
    )
    # Fitted sizes include the PSF: deconvolve if its size is given.
    if cols.get("psf_major_arcsec"):
        pmaj = col("psf_major_arcsec", scale=units.get("major", 1.0))
        pmin = (
            col("psf_minor_arcsec", scale=units.get("minor", 1.0)) if cols.get("psf_minor_arcsec") else pmaj
        )
        sky.major_arcsec = np.sqrt(np.clip(sky.major_arcsec**2 - pmaj**2, 0, None))
        sky.minor_arcsec = np.sqrt(np.clip(sky.minor_arcsec**2 - pmin**2, 0, None))
    fit = cfg.get("spectral_fit") or {}
    n_fit = None
    if fit.get("band_flux_pattern"):
        sky.alpha, sky.curvature, n_fit = fit_spectra(
            table, fit, sky.ref_freq_hz, float(cfg.get("default_alpha", -0.8))
        )
    sky = clean(sky, cfg)
    meta = {"catalogue_sha256": file_sha256(path), "n_rows": n, **sky.stats()}
    if n_fit is not None:
        meta["n_spectral_fits"] = n_fit
    log.info("catalogue loaded: %d rows, %d usable components", n, len(sky))
    return sky, meta


def clean(sky: SkyModel, cfg: dict) -> SkyModel:
    """Drop rows that can't be modelled, and fill spectral defaults."""
    sky.alpha = np.where(np.isfinite(sky.alpha), sky.alpha, cfg.get("default_alpha", -0.8))
    for name in ("curvature", "major_arcsec", "minor_arcsec", "pa_deg", "q_jy", "u_jy", "v_jy"):
        arr = getattr(sky, name)
        setattr(sky, name, np.where(np.isfinite(arr), arr, 0.0))
    point_below = float(cfg.get("point_below_arcsec", 0.0) or 0.0)
    small = sky.major_arcsec <= point_below
    sky.major_arcsec = np.where(small, 0.0, sky.major_arcsec)
    sky.minor_arcsec = np.where(small, 0.0, np.minimum(sky.minor_arcsec, sky.major_arcsec))
    ok = (
        np.isfinite(sky.ra_deg)
        & np.isfinite(sky.dec_deg)
        & np.isfinite(sky.flux_jy)
        & (sky.flux_jy > 0)
        & np.isfinite(sky.ref_freq_hz)
        & (sky.ref_freq_hz > 0)
    )
    dropped = int(np.count_nonzero(~ok))
    if dropped:
        log.info("dropped %d components with missing/invalid position, flux or frequency", dropped)
    return sky.take(np.flatnonzero(ok))


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
def angular_separation_deg(ra1, dec1, ra2, dec2) -> np.ndarray:
    ra1, dec1, ra2, dec2 = map(np.deg2rad, (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def select_region(
    sky: SkyModel, ra0: float, dec0: float, radius_deg: float, min_flux_jy: float = 0.0
) -> SkyModel:
    sep = angular_separation_deg(sky.ra_deg, sky.dec_deg, ra0, dec0)
    return sky.take(np.flatnonzero((sep <= radius_deg) & (sky.flux_jy >= min_flux_jy)))


def flux_at(sky: SkyModel, freq_hz: float) -> np.ndarray:
    x = np.log(freq_hz / sky.ref_freq_hz)
    return sky.flux_jy * np.exp(sky.alpha * x + sky.curvature * x**2)


def brightest(sky: SkyModel, n: int | None, freq_hz: float | None = None) -> SkyModel:
    """The ``n`` brightest components (at ``freq_hz``, or at their reference frequencies)."""
    if n is None or n >= len(sky):
        order = np.argsort(-(flux_at(sky, freq_hz) if freq_hz else sky.flux_jy), kind="stable")
        return sky.take(order)
    s = flux_at(sky, freq_hz) if freq_hz else sky.flux_jy
    order = np.argsort(-s, kind="stable")[:n]
    return sky.take(order)


def synthetic(n: int, ra0: float, dec0: float, radius_deg: float, seed: int = 1) -> SkyModel:
    """A random GLEAM-like sky (for smoke tests and unit tests; no real data)."""
    rng = np.random.default_rng(seed)
    r = radius_deg * np.sqrt(rng.uniform(0, 1, n))
    theta = rng.uniform(0, 2 * np.pi, n)
    dec = dec0 + r * np.sin(theta)
    ra = (ra0 + r * np.cos(theta) / np.cos(np.deg2rad(dec))) % 360
    # Power-law source counts, 0.05 - 50 Jy.
    flux = 0.05 * (1 - rng.uniform(0, 1, n)) ** (-1 / 0.8)
    flux = np.minimum(flux, 50.0)
    gauss = rng.uniform(0, 1, n) < 0.1
    major = np.where(gauss, rng.uniform(60, 300, n), 0.0)
    minor = np.where(gauss, major * rng.uniform(0.3, 1.0, n), 0.0)
    return SkyModel(
        name=np.array([f"syn{i:06d}" for i in range(n)]),
        ra_deg=ra,
        dec_deg=dec,
        flux_jy=flux,
        ref_freq_hz=np.full(n, 200e6),
        alpha=rng.normal(-0.8, 0.2, n),
        curvature=np.where(rng.uniform(0, 1, n) < 0.1, rng.normal(0, 0.2, n), 0.0),
        major_arcsec=major,
        minor_arcsec=minor,
        pa_deg=np.where(gauss, rng.uniform(0, 180, n), 0.0),
        q_jy=np.zeros(n),
        u_jy=np.zeros(n),
        v_jy=np.zeros(n),
    )


# ---------------------------------------------------------------------------
# Faint population under a catalogue
# ---------------------------------------------------------------------------
def concat(*skies: SkyModel) -> SkyModel:
    return SkyModel(
        **{f.name: np.concatenate([np.asarray(getattr(s, f.name)) for s in skies]) for f in fields(SkyModel)}
    )


def completeness_flux(flux_jy: np.ndarray, dex: float = 0.1, min_sources: int = 200) -> float | None:
    """A catalogue's completeness flux: the turnover of its differential counts dN/dlogS.

    Counts rise towards fainter fluxes until incompleteness sets in, so the
    peak of the log-binned histogram marks where the catalogue stops being
    complete. Returns the centre of the peak bin (Jy), or None with too few
    sources to tell. Only aggregate numbers leave this function.
    """
    s = np.asarray(flux_jy, dtype=float)
    s = s[np.isfinite(s) & (s > 0)]
    if len(s) < min_sources:
        return None
    lo, hi = np.log10(s.min()), np.log10(s.max())
    edges = np.arange(lo, hi + dex, dex)
    if len(edges) < 3:
        return None
    counts, edges = np.histogram(np.log10(s), bins=edges)
    k = int(np.argmax(counts))
    return float(10 ** (0.5 * (edges[k] + edges[k + 1])))


def add_faint(
    bright: SkyModel,
    faint: SkyModel,
    budget: int,
    freq_hz: float,
    completeness_jy: float | None = None,
    floor_jy: float | None = None,
) -> tuple[SkyModel, dict]:
    """Merge a faint population (T-RECS) under a bright catalogue, without double counting.

    * Above the completeness flux S_c (estimated from ``bright`` unless given)
      the sky is the catalogue; below it, the faint population. Catalogue
      sources fainter than S_c (where it is incomplete) are dropped from the
      merged sky.
    * The faint sources are added brightest first until the merged sky holds
      ``budget`` components, or down to ``floor_jy`` if given (still capped by
      the budget). The faintest flux added is reported as the floor.

    Fluxes are compared at ``freq_hz``. Returns the merged sky and aggregate
    metadata (S_c, floor, counts).
    """
    s_bright = flux_at(bright, freq_hz)
    est = completeness_flux(s_bright)
    s_c = float(completeness_jy) if completeness_jy else est
    meta = {"faint_freq_hz": freq_hz, "completeness_jy_estimated": est}
    if s_c is None:
        log.warning("too few catalogue sources to estimate its completeness; no faint layer added")
        meta.update(completeness_jy=None, faint_added=0, floor_jy=None)
        return bright, meta
    keep_bright = bright.take(np.flatnonzero(s_bright >= s_c))
    s_faint = flux_at(faint, freq_hz)
    cand = np.flatnonzero(s_faint < s_c)
    if floor_jy:
        cand = cand[s_faint[cand] >= float(floor_jy)]
    order = cand[np.argsort(-s_faint[cand], kind="stable")]
    room = max(0, int(budget) - len(keep_bright))
    order = order[:room]
    added = faint.take(order)
    floor = float(s_faint[order[-1]]) if len(order) else None
    merged = concat(keep_bright, added)
    meta.update(
        completeness_jy=s_c,
        floor_jy=floor,
        catalogue_kept=len(keep_bright),
        catalogue_dropped_below_completeness=len(bright) - len(keep_bright),
        faint_available_below_completeness=int(len(cand)),
        faint_added=len(added),
        merged_components=len(merged),
    )
    log.info(
        "faint layer: S_c=%.3g Jy at %.0f MHz, floor=%s Jy, %d catalogue + %d faint components",
        s_c,
        freq_hz / 1e6,
        f"{floor:.3g}" if floor else "-",
        len(keep_bright),
        len(added),
    )
    return merged, meta


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_oskar(sky: SkyModel, path: Path) -> Path:
    """OSKAR sky model text format.

    Columns: RA Dec I Q U V ref_freq spectral_index rotation_measure maj min pa.
    OSKAR has no spectral curvature term, so curved spectra are written with
    their local spectral index at the reference frequency. This only changes
    the simulated sky slightly (accuracy, not timing); the other writers keep
    the curvature, and the predict cross-check uses the same model for each tool.
    """
    data = np.column_stack(
        [
            sky.ra_deg,
            sky.dec_deg,
            sky.flux_jy,
            sky.q_jy,
            sky.u_jy,
            sky.v_jy,
            sky.ref_freq_hz,
            sky.alpha,
            np.zeros(len(sky)),
            sky.major_arcsec,
            sky.minor_arcsec,
            sky.pa_deg,
        ]
    )
    header = (
        "RA(deg) Dec(deg) I(Jy) Q U V RefFreq(Hz) SpectralIndex RM(rad/m^2) "
        "FWHMmaj(arcsec) FWHMmin(arcsec) PA(deg)"
    )
    np.savetxt(path, data, fmt="%.10g", header=header)
    return Path(path)


def _ra_hms(ra_deg: float) -> str:
    h = (ra_deg % 360) / 15
    hh = int(h)
    m = (h - hh) * 60
    mm = int(m)
    ss = (m - mm) * 60
    if ss >= 59.9999995:
        ss, mm = 0.0, mm + 1
    if mm >= 60:
        mm, hh = 0, (hh + 1) % 24
    return f"{hh:02d}:{mm:02d}:{ss:09.6f}"


def _dec_dms(dec_deg: float) -> str:
    sign = "-" if dec_deg < 0 else "+"
    d = abs(dec_deg)
    dd = int(d)
    m = (d - dd) * 60
    mm = int(m)
    ss = (m - mm) * 60
    if ss >= 59.999995:
        ss, mm = 0.0, mm + 1
    if mm >= 60:
        mm, dd = 0, dd + 1
    return f"{sign}{dd:02d}.{mm:02d}.{ss:08.5f}"


def write_bbs(sky: SkyModel, path: Path) -> Path:
    """DP3 / makesourcedb (BBS) text sky model with logarithmic spectral terms.

    DP3: I(nu) = I0 * 10^(sum_i c_i log10(nu/nu0)^i) with LogarithmicSI=true,
    so c1 = alpha and c2 = q ln(10) for the internal natural-log curvature q.

    Every component goes in one patch, ``all``: DDECal solves one direction per
    patch, and a component without a patch is a patch of its own, which would
    make direction-independent calibration a many-direction solve.
    """
    # The patch position: the flux-weighted mean direction.
    ra, dec, w = np.deg2rad(sky.ra_deg), np.deg2rad(sky.dec_deg), np.abs(sky.flux_jy) + 1e-30
    x, y, z = (np.sum(w * v) for v in (np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))
    ra0 = float(np.rad2deg(np.arctan2(y, x))) % 360.0 if len(sky) else 0.0
    dec0 = float(np.rad2deg(np.arctan2(z, np.hypot(x, y)))) if len(sky) else 0.0
    lines = [
        "format = Name, Type, Patch, Ra, Dec, I, Q, U, V, ReferenceFrequency, SpectralIndex, "
        "LogarithmicSI, MajorAxis, MinorAxis, Orientation",
        f", , all, {_ra_hms(ra0)}, {_dec_dms(dec0)}",
    ]
    for i in range(len(sky)):
        gauss = sky.major_arcsec[i] > 0
        c2 = sky.curvature[i] * LN10
        si = f"[{sky.alpha[i]:.8g},{c2:.8g}]" if sky.curvature[i] != 0 else f"[{sky.alpha[i]:.8g}]"
        lines.append(
            ", ".join(
                [
                    str(sky.name[i]).replace(",", "_").replace(" ", "_"),
                    "GAUSSIAN" if gauss else "POINT",
                    "all",
                    _ra_hms(sky.ra_deg[i]),
                    _dec_dms(sky.dec_deg[i]),
                    f"{sky.flux_jy[i]:.10g}",
                    f"{sky.q_jy[i]:.10g}",
                    f"{sky.u_jy[i]:.10g}",
                    f"{sky.v_jy[i]:.10g}",
                    f"{sky.ref_freq_hz[i]:.10g}",
                    si,
                    "true",
                    f"{sky.major_arcsec[i]:.8g}" if gauss else "",
                    f"{sky.minor_arcsec[i]:.8g}" if gauss else "",
                    f"{sky.pa_deg[i]:.8g}" if gauss else "",
                ]
            )
        )
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def write_hyperdrive(sky: SkyModel, path: Path) -> Path:
    """hyperdrive YAML source list (one single-component source per component).

    Written by hand rather than with PyYAML: it is much faster for 10^5
    components and the format is simple.
    """
    out = []
    for i in range(len(sky)):
        name = str(sky.name[i]).replace(":", "_").replace(" ", "_")
        if sky.major_arcsec[i] > 0:
            comp = (
                f"    comp_type:\n      gaussian:\n        maj: {sky.major_arcsec[i]:.8g}\n"
                f"        min: {sky.minor_arcsec[i]:.8g}\n        pa: {sky.pa_deg[i]:.8g}\n"
            )
        else:
            comp = "    comp_type: point\n"
        fd = (
            f"        fd:\n          freq: {sky.ref_freq_hz[i]:.10g}\n          i: {sky.flux_jy[i]:.10g}\n"
            f"          q: {sky.q_jy[i]:.10g}\n          u: {sky.u_jy[i]:.10g}\n"
            f"          v: {sky.v_jy[i]:.10g}\n"
        )
        if sky.curvature[i] != 0:
            flux = (
                f"    flux_type:\n      curved_power_law:\n        si: {sky.alpha[i]:.8g}\n{fd}"
                f"        q: {sky.curvature[i]:.8g}\n"
            )
        else:
            flux = f"    flux_type:\n      power_law:\n        si: {sky.alpha[i]:.8g}\n{fd}"
        out.append(f"{name}:\n  - ra: {sky.ra_deg[i]:.10f}\n    dec: {sky.dec_deg[i]:.10f}\n{comp}{flux}")
    Path(path).write_text("".join(out))
    return Path(path)


def write_all(sky: SkyModel, stem: Path) -> dict[str, Path]:
    """Write the same model for every tool. Returns {format: path}."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    return {
        "oskar": write_oskar(sky, stem.with_suffix(".osm")),
        "bbs": write_bbs(sky, stem.with_suffix(".skymodel")),
        "hyperdrive": write_hyperdrive(sky, stem.parent / f"srclist_{stem.name}.yaml"),
    }
