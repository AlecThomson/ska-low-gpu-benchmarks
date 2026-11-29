"""One sky model, written for every tool (OSKAR, DP3/BBS, hyperdrive).

The source catalogue is the pre-release GLEAM-X catalogue, which is RESTRICTED
DATA. This module therefore:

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
    return [c for c in wanted if c not in colnames]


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
    sky = clean(sky, cfg)
    meta = {"catalogue_sha256": file_sha256(path), "n_rows": n, **sky.stats()}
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
    """
    lines = [
        "format = Name, Type, Ra, Dec, I, Q, U, V, ReferenceFrequency, SpectralIndex, "
        "LogarithmicSI, MajorAxis, MinorAxis, Orientation"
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
