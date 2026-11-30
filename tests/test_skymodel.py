from __future__ import annotations

import math

import numpy as np
import yaml

from sksgpu.skymodel import (
    LN10,
    brightest,
    check_columns,
    flux_at,
    load_catalogue,
    select_region,
    synthetic,
    write_all,
    write_bbs,
)


def test_synthetic_and_selection():
    sky = synthetic(500, 0.0, -27.0, 10.0, seed=2)
    assert len(sky) == 500
    sel = select_region(sky, 0.0, -27.0, 5.0)
    assert 0 < len(sel) < 500
    top = brightest(sky, 10)
    assert len(top) == 10 and np.all(np.diff(top.flux_jy) <= 0)


def test_writers_roundtrip(tmp_path):
    sky = synthetic(50, 10.0, -27.0, 5.0, seed=4)
    paths = write_all(sky, tmp_path / "cal_50")
    osm = np.loadtxt(paths["oskar"])
    assert osm.shape == (50, 12)
    srcs = yaml.safe_load(paths["hyperdrive"].read_text())
    assert len(srcs) == 50
    comp = next(iter(srcs.values()))[0]
    assert {"ra", "dec", "comp_type", "flux_type"} <= set(comp)
    bbs = paths["bbs"].read_text().splitlines()
    assert bbs[0].startswith("format =") and len(bbs) == 52
    # One patch for every component, so DDECal solves one direction (DI calibration).
    assert ", Patch," in bbs[0] and bbs[1].startswith(", , all,")
    assert all(line.split(", ")[2] == "all" for line in bbs[2:])


def test_bbs_curvature_conversion(tmp_path):
    """DP3's log10 polynomial must give the same flux as the natural-log curved power law."""
    sky = synthetic(1, 0.0, -27.0, 1.0, seed=5)
    sky.curvature[:] = 0.3
    sky.alpha[:] = -0.7
    line = write_bbs(sky, tmp_path / "m.skymodel").read_text().splitlines()[2]
    si = line.split("[")[1].split("]")[0]
    c1, c2 = (float(x) for x in si.split(","))
    nu = 150e6
    r = nu / sky.ref_freq_hz[0]
    dp3 = sky.flux_jy[0] * 10 ** (c1 * math.log10(r) + c2 * math.log10(r) ** 2)
    assert math.isclose(dp3, flux_at(sky, nu)[0], rel_tol=1e-6)
    assert math.isclose(c2, 0.3 * LN10, rel_tol=1e-6)


def test_load_catalogue_uses_configured_columns(cfg, synthetic_catalogue):
    scfg = {**cfg.skymodel, "catalogue": str(synthetic_catalogue), "format": "fits", "hdu": 1}
    sky, meta = load_catalogue(scfg)
    assert len(sky) == 199  # the NaN-flux row is dropped
    assert meta["n_rows"] == 200 and len(meta["catalogue_sha256"]) == 64
    # Metadata never contains rows (names/positions).
    assert set(meta) <= {
        "catalogue_sha256",
        "n_rows",
        "n_components",
        "n_gaussian",
        "n_curved",
        "total_flux_jy",
    }


def test_check_columns(cfg):
    names = [v for v in cfg.skymodel["columns"].values() if v]
    assert check_columns(cfg.skymodel, names) == []
    assert check_columns(cfg.skymodel, names[1:]) == [names[0]]


def _band_catalogue(tmp_path, n=400, curved=False, errors=True):
    """A catalogue with sub-band fluxes (GLEAM-X style) and known spectra."""
    from astropy.table import Table

    rng = np.random.default_rng(7)
    t = Table()
    t["Name"] = [f"b{i}" for i in range(n)]
    t["RA"] = rng.uniform(0, 10, n)
    t["Dec"] = rng.uniform(-30, -20, n)
    s0 = rng.uniform(0.1, 5, n)
    alpha = rng.normal(-0.7, 0.3, n)
    q = rng.normal(0, 0.2, n) if curved else np.zeros(n)
    t["Fwide"] = s0
    t["a"], t["b"], t["pa"] = np.full(n, 130.0), np.full(n, 110.0), np.zeros(n)
    t["psfa"], t["psfb"] = np.full(n, 120.0), np.full(n, 100.0)
    for mhz in (76, 99, 122, 151, 181, 204, 227):
        x = np.log(mhz / 200.0)
        flux = s0 * np.exp(alpha * x + q * x**2)
        t[f"F{mhz:03d}"] = flux
        if errors:
            t[f"e_F{mhz:03d}"] = 0.01 * flux
    t["F076"][:5] = np.nan  # a few missing bands
    t["F099"][:5] = -1.0
    path = tmp_path / "bands.fits"
    t.write(path)
    return path, alpha, q


def _band_cfg(cfg, path, fit="power_law", errors=True):
    return {
        **cfg.skymodel,
        "catalogue": str(path),
        "format": "fits",
        "hdu": 1,
        "ref_freq_hz": 200e6,
        "point_below_arcsec": 0.0,
        "columns": {
            "name": "Name",
            "ra_deg": "RA",
            "dec_deg": "Dec",
            "flux_jy": "Fwide",
            "ref_freq_hz": None,
            "alpha": None,
            "curvature": None,
            "major_arcsec": "a",
            "minor_arcsec": "b",
            "pa_deg": "pa",
            "psf_major_arcsec": "psfa",
            "psf_minor_arcsec": "psfb",
        },
        "spectral_fit": {
            "band_flux_pattern": r"^F(\d{3})$",
            "band_error_prefix": "e_" if errors else None,
            "fit": fit,
        },
    }


def test_spectral_fit_from_sub_bands(tmp_path, cfg):
    path, alpha, _ = _band_catalogue(tmp_path)
    scfg = _band_cfg(cfg, path)
    assert check_columns(scfg, ["Name", "RA", "Dec", "Fwide", "a", "b", "pa", "psfa", "psfb", "F076"]) == []
    assert (
        "band_flux_pattern"
        in check_columns(scfg, ["Name", "RA", "Dec", "Fwide", "a", "b", "pa", "psfa", "psfb"])[0]
    )
    sky, meta = load_catalogue(scfg)
    assert np.allclose(sky.alpha, alpha, atol=1e-6) and np.all(sky.curvature == 0)
    assert meta["n_spectral_fits"] == 400
    # Sizes are deconvolved by the PSF: sqrt(130^2 - 120^2) = 50, sqrt(110^2 - 100^2) ~ 45.8.
    assert np.allclose(sky.major_arcsec, 50.0) and np.allclose(sky.minor_arcsec, np.sqrt(110**2 - 100**2))


def test_spectral_fit_curved_and_without_errors(tmp_path, cfg):
    path, alpha, q = _band_catalogue(tmp_path, curved=True, errors=False)
    sky, meta = load_catalogue(_band_cfg(cfg, path, fit="curved", errors=False))
    assert np.allclose(sky.alpha, alpha, atol=1e-6) and np.allclose(sky.curvature, q, atol=1e-6)
    # Too few valid bands: the default index, no curvature.
    scfg = _band_cfg(cfg, path, fit="curved", errors=False)
    scfg["spectral_fit"]["min_bands"] = 8
    sky, meta = load_catalogue(scfg)
    assert meta["n_spectral_fits"] == 0 and np.allclose(sky.alpha, scfg["default_alpha"])
