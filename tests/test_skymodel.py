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
    assert bbs[0].startswith("format =") and len(bbs) == 51


def test_bbs_curvature_conversion(tmp_path):
    """DP3's log10 polynomial must give the same flux as the natural-log curved power law."""
    sky = synthetic(1, 0.0, -27.0, 1.0, seed=5)
    sky.curvature[:] = 0.3
    sky.alpha[:] = -0.7
    line = write_bbs(sky, tmp_path / "m.skymodel").read_text().splitlines()[1]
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
