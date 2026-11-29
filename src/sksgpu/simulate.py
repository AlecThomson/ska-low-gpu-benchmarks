"""Simulate datasets with OSKAR, corrupt them with known gains, and check the MS.

The pure parts (start time, OSKAR settings, gain generation/application, frame
maths) don't need casacore and are unit-tested; the MS I/O parts import
python-casacore lazily.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

from .datasets import Dataset
from .telescope import ArrayModel, itrf_to_geodetic, oskar_feed_angle_deg

log = logging.getLogger(__name__)

SIDEREAL_RATIO = 1.002737909350795  # sidereal / solar


# ---------------------------------------------------------------------------
# Observation timing
# ---------------------------------------------------------------------------
def transit_start_time(ra_deg: float, lon_deg: float, date: str, duration_s: float) -> str:
    """UTC start time (ISO) so the observation is centred on the transit of ``ra_deg``."""
    from astropy import units as u
    from astropy.time import Time

    t0 = Time(f"{date}T00:00:00", scale="utc")
    lst0 = t0.sidereal_time("apparent", longitude=lon_deg * u.deg).deg
    dlst_deg = (ra_deg - lst0) % 360.0
    t_mid = t0 + (dlst_deg / 15.0 / SIDEREAL_RATIO) * u.hour
    start = t_mid - (duration_s / 2) * u.s
    return start.utc.isot


# ---------------------------------------------------------------------------
# OSKAR settings
# ---------------------------------------------------------------------------
def oskar_settings(
    obs_cfg: dict,
    ds: Dataset,
    telescope_dir: Path,
    sky_file: Path,
    ms_path: Path,
    start_time_utc: str,
    use_gpus: bool | None = None,
) -> str:
    """Return the text of an ``oskar_sim_interferometer`` settings (.ini) file."""
    o = obs_cfg.get("oskar") or {}
    pc = obs_cfg["phase_centre"]
    gpus = o.get("use_gpus", True) if use_gpus is None else use_gpus
    pattern = o.get("element_pattern", "dipole")
    lines = [
        "[General]",
        "app=oskar_sim_interferometer",
        "",
        "[simulator]",
        f"double_precision={str(o.get('double_precision', True)).lower()}",
        f"use_gpus={str(gpus).lower()}",
        f"max_sources_per_chunk={int(o.get('max_sources_per_chunk', 16384))}",
        "keep_log_file=true",
        "",
        "[sky]",
        f"oskar_sky_model/file={sky_file}",
        "",
        "[observation]",
        f"phase_centre_ra_deg={pc['ra_deg']}",
        f"phase_centre_dec_deg={pc['dec_deg']}",
        # OSKAR's start frequency is the centre of the first channel.
        f"start_frequency_hz={ds.start_freq_hz + ds.channel_width_hz / 2:.6f}",
        f"num_channels={ds.n_chan}",
        f"frequency_inc_hz={ds.channel_width_hz:.6f}",
        f"start_time_utc={start_time_utc.replace('T', ' ')}",
        f"length={ds.duration_s:.6f}",
        f"num_time_steps={ds.n_time}",
        "",
        "[telescope]",
        f"input_directory={telescope_dir}",
        f"pol_mode={obs_cfg.get('polarisation', 'Full')}",
        f"normalise_beams_at_phase_centre={str(o.get('normalise_beams_at_phase_centre', True)).lower()}",
        "allow_station_beam_duplication=false",
    ]
    if pattern == "dipole":
        lines += [
            "aperture_array/element_pattern/enable_numerical=false",
            "aperture_array/element_pattern/functional_type=Dipole",
            "aperture_array/element_pattern/dipole_length=0.5",
            "aperture_array/element_pattern/dipole_length_units=Wavelengths",
        ]
    elif pattern == "isotropic":
        lines += [
            "aperture_array/element_pattern/enable_numerical=false",
            "aperture_array/element_pattern/functional_type=Isotropic (unpolarised)",
        ]
    elif pattern == "feko_h5":
        # The FEKO h5 files must be in the telescope model (see link_feko_files).
        lines += ["aperture_array/element_pattern/enable_numerical=true"]
    else:
        raise ValueError(f"unknown oskar.element_pattern {pattern!r}")
    lines += [
        "",
        "[interferometer]",
        f"channel_bandwidth_hz={ds.channel_width_hz:.6f}",
        f"time_average_sec={ds.integration_s:.6f}",
        "correlation_type=Cross-correlations",
        f"ms_filename={ms_path}",
        "",
    ]
    return "\n".join(lines)


def link_feko_files(feko_dir: Path, telescope_dir: Path) -> int:
    """Symlink FEKO spherical-wave h5 files into the telescope root (OSKAR picks up '*FEKO*.h5')."""
    n = 0
    for f in sorted(Path(feko_dir).glob("*FEKO*.h5")):
        dst = Path(telescope_dir) / f.name
        if not dst.exists():
            dst.symlink_to(f.resolve())
        n += 1
    if n == 0:
        raise FileNotFoundError(f"no '*FEKO*.h5' files in {feko_dir}")
    return n


# ---------------------------------------------------------------------------
# Gains and noise
# ---------------------------------------------------------------------------
def make_gains(n_block: int, n_ant: int, corr_cfg: dict) -> np.ndarray:
    """Random 2x2 Jones gains, shape (n_block, n_ant, 2, 2), constant per solution block."""
    rng = np.random.default_rng(int(corr_cfg.get("seed", 1)))
    amp = 1.0 + float(corr_cfg.get("gain_amp_sigma", 0.1)) * rng.standard_normal((n_block, n_ant, 2))
    ph = np.deg2rad(float(corr_cfg.get("gain_phase_sigma_deg", 30.0))) * rng.standard_normal(
        (n_block, n_ant, 2)
    )
    g = np.zeros((n_block, n_ant, 2, 2), dtype=np.complex128)
    g[..., 0, 0] = amp[..., 0] * np.exp(1j * ph[..., 0])
    g[..., 1, 1] = amp[..., 1] * np.exp(1j * ph[..., 1])
    leak = float(corr_cfg.get("leakage_sigma", 0.0))
    if leak:
        off = leak * (
            rng.standard_normal((n_block, n_ant, 2)) + 1j * rng.standard_normal((n_block, n_ant, 2))
        )
        g[..., 0, 1] = off[..., 0]
        g[..., 1, 0] = off[..., 1]
    return g


def apply_gains(
    data: np.ndarray, ant1: np.ndarray, ant2: np.ndarray, block: np.ndarray, gains: np.ndarray
) -> np.ndarray:
    """V'_pq = G_p V_pq G_q^H for MS-ordered data (rows, chan, 4 = XX XY YX YY)."""
    rows, nchan, _ = data.shape
    v = data.reshape(rows, nchan, 2, 2)
    gp = gains[block, ant1][:, None]  # (rows, 1, 2, 2)
    gq = gains[block, ant2][:, None]
    out = gp @ v @ np.conj(np.swapaxes(gq, -1, -2))
    return out.reshape(rows, nchan, 4).astype(data.dtype, copy=False)


def add_noise(data: np.ndarray, rms_jy: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex Gaussian noise with ``rms_jy`` on each of the real and imaginary parts."""
    if rms_jy <= 0:
        return data
    noise = rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape)
    return (data + rms_jy * noise).astype(data.dtype, copy=False)


def corrupt_ms(ms_path: Path, corr_cfg: dict, out_gains: Path, chunk_rows: int = 200_000) -> dict:
    """Corrupt DATA in place with known gains (+ noise); save the true gains."""
    from casacore.tables import table

    with table(str(ms_path), ack=False) as t:
        n_ant = table(str(Path(ms_path) / "ANTENNA"), ack=False).nrows()
        times = np.unique(t.getcol("TIME"))
        interval = int(corr_cfg.get("solution_interval_timesteps", 8))
        n_block = max(1, math.ceil(len(times) / interval))
        gains = make_gains(n_block, n_ant, corr_cfg)
        rng = np.random.default_rng(int(corr_cfg.get("seed", 1)) + 1)
        rms = float(corr_cfg.get("noise_rms_jy", 0.0))
    with table(str(ms_path), readonly=False, ack=False) as t:
        nrow = t.nrows()
        for start in range(0, nrow, chunk_rows):
            n = min(chunk_rows, nrow - start)
            data = t.getcol("DATA", startrow=start, nrow=n)
            a1 = t.getcol("ANTENNA1", startrow=start, nrow=n)
            a2 = t.getcol("ANTENNA2", startrow=start, nrow=n)
            tidx = np.searchsorted(times, t.getcol("TIME", startrow=start, nrow=n))
            data = apply_gains(data, a1, a2, tidx // interval, gains)
            data = add_noise(data, rms, rng)
            t.putcol("DATA", data, startrow=start, nrow=n)
    np.savez(out_gains, gains=gains, interval=interval, times=times)
    return {"n_block": n_block, "n_ant": n_ant, "interval": interval, "noise_rms_jy": rms}


# ---------------------------------------------------------------------------
# MS checks (PHASED_ARRAY etc.)
# ---------------------------------------------------------------------------
def enu_to_ecef_matrix(lon_deg: float, lat_deg: float) -> np.ndarray:
    """3x3 matrix whose columns are the local East, North, Up unit vectors in ECEF."""
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    e = [-np.sin(lon), np.cos(lon), 0.0]
    n = [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    u = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    return np.array([e, n, u]).T


def expected_element_offsets_itrf(station_itrf: np.ndarray, elements_enu: np.ndarray) -> np.ndarray:
    """(N, 3) ITRF offsets of elements given in the station's local ENU frame."""
    lon, lat, _ = itrf_to_geodetic(list(station_itrf))
    return np.asarray(elements_enu)[:, :3] @ enu_to_ecef_matrix(lon, lat).T


def _as_n3(arr: np.ndarray, n_el: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.shape == (n_el, 3):
        return arr
    if arr.shape == (3, n_el):
        return arr.T
    raise ValueError(f"unexpected ELEMENT_OFFSET shape {arr.shape} for {n_el} elements")


def check_ms(ms_path: Path, model: ArrayModel, expect: Dataset | None = None, fix: bool = False) -> dict:
    """Sanity-check a simulated MS against the array model (and dataset, if given).

    Checks: station count, channels, timesteps, correlations, TELESCOPE_NAME,
    the PHASED_ARRAY table's ELEMENT_OFFSET against the true element positions,
    and the COORDINATE_AXES rotation against the feed angle. With ``fix``, the
    element offsets are rewritten from the true positions.

    Returns a report dict with ``ok`` and a list of ``problems``.
    """
    from casacore.tables import table

    ms_path = Path(ms_path)
    problems: list[str] = []
    report: dict = {"ms": str(ms_path)}
    with table(str(ms_path / "ANTENNA"), ack=False) as ant:
        n_ant = ant.nrows()
        ant_pos = ant.getcol("POSITION")
    report["n_station"] = n_ant
    if n_ant != model.n_station:
        problems.append(f"ANTENNA has {n_ant} rows, array model has {model.n_station} stations")
    with table(str(ms_path / "SPECTRAL_WINDOW"), ack=False) as spw:
        n_chan = int(spw.getcell("NUM_CHAN", 0))
    with table(str(ms_path / "POLARIZATION"), ack=False) as pol:
        n_corr = int(pol.getcell("NUM_CORR", 0))
    with table(str(ms_path), ack=False) as t:
        n_time = len(np.unique(t.getcol("TIME")))
        nrow = t.nrows()
    report.update(n_chan=n_chan, n_time=n_time, n_corr=n_corr, nrow=nrow)
    if n_corr != 4:
        problems.append(f"expected 4 correlations, found {n_corr}")
    if expect is not None:
        if n_chan != expect.n_chan:
            problems.append(f"expected {expect.n_chan} channels, found {n_chan}")
        if n_time != expect.n_time:
            problems.append(f"expected {expect.n_time} timesteps, found {n_time}")
        if nrow != expect.n_time * expect.n_baseline:
            problems.append(f"expected {expect.n_time * expect.n_baseline} rows, found {nrow}")
    try:
        with table(str(ms_path / "OBSERVATION"), ack=False) as obs:
            report["telescope_name"] = str(obs.getcell("TELESCOPE_NAME", 0))
    except RuntimeError:
        problems.append("no OBSERVATION table")

    pa_path = ms_path / "PHASED_ARRAY"
    if not pa_path.exists():
        problems.append("no PHASED_ARRAY table (EveryBeam/hyperdrive SKA-Low beams need it)")
    else:
        max_err = 0.0
        axis_err = []
        with table(str(pa_path), readonly=not fix, ack=False) as pa:
            if pa.nrows() != n_ant:
                problems.append(f"PHASED_ARRAY has {pa.nrows()} rows for {n_ant} stations")
            for i, st in enumerate(model.stations[: pa.nrows()]):
                want = expected_element_offsets_itrf(ant_pos[i], st.elements_enu_m)
                raw = pa.getcell("ELEMENT_OFFSET", i)
                have = _as_n3(raw, st.n_elements)
                max_err = max(max_err, float(np.max(np.abs(have - want))))
                if fix:
                    pa.putcell("ELEMENT_OFFSET", i, want if raw.shape == want.shape else want.T)
                # Station p-axis vs east rotated by the feed angle (diagnostic).
                axes = np.asarray(pa.getcell("COORDINATE_AXES", i))
                lon, lat, _ = itrf_to_geodetic(list(ant_pos[i]))
                m = enu_to_ecef_matrix(lon, lat)
                a = np.deg2rad(oskar_feed_angle_deg(st.rotation_deg))
                p_want = m @ np.array([np.cos(a), np.sin(a), 0.0])
                cands = [axes[:, 0], axes[0, :]]
                axis_err.append(
                    min(
                        float(np.degrees(np.arccos(np.clip(abs(c @ p_want) / np.linalg.norm(c), -1, 1))))
                        for c in cands
                    )
                )
        report["element_offset_max_err_m"] = max_err
        report["axis_angle_err_deg_max"] = max(axis_err) if axis_err else None
        if max_err > 0.01 and not fix:
            problems.append(
                f"PHASED_ARRAY ELEMENT_OFFSET differs from the true layout by up to {max_err:.3f} m "
                "(run `sksgpu check-ms --fix`)"
            )
        if report["axis_angle_err_deg_max"] and report["axis_angle_err_deg_max"] > 0.5:
            problems.append(
                f"PHASED_ARRAY COORDINATE_AXES differ from the feed angles by up to "
                f"{report['axis_angle_err_deg_max']:.2f} deg (check the feed-angle sign convention)"
            )
        if fix:
            report["fixed_element_offsets"] = True
    report["problems"] = problems
    report["ok"] = not problems
    return report


def save_report(report: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(report, indent=1, default=str))
