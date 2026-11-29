from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from sksgpu.config import Config

# The tests use the tracked configuration only, not a local site profile or
# overlay (tests that need one set SKSGPU_OVERLAYS=1 themselves).
os.environ["SKSGPU_OVERLAYS"] = "0"

HAS_ARRAY = importlib.util.find_spec("ska_ost_array_config") is not None
HAS_CASACORE = importlib.util.find_spec("casacore") is not None

needs_array = pytest.mark.skipif(not HAS_ARRAY, reason="needs ska-ost-array-config")
needs_casacore = pytest.mark.skipif(not HAS_CASACORE, reason="needs python-casacore")


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config.load()


@pytest.fixture
def env_dirs(tmp_path, monkeypatch):
    """Point the storage variables at temporary directories."""
    scratch, local, sif, beam = (tmp_path / d for d in ("scratch", "local", "sif", "beam"))
    for d in (scratch, local, sif, beam):
        d.mkdir()
    monkeypatch.setenv("SKSGPU_DATA", str(scratch))
    monkeypatch.setenv("SKSGPU_LOCAL", str(local))
    monkeypatch.setenv("SKSGPU_SIF", str(sif))
    monkeypatch.setenv("SKSGPU_BEAMDATA", str(beam))
    return {"scratch": scratch, "local": local, "sif": sif, "beam": beam}


@pytest.fixture
def synthetic_catalogue(tmp_path, cfg) -> Path:
    """A FITS catalogue with the *configured* column names and random sources (no real data)."""
    from astropy.table import Table

    cols = cfg.skymodel["columns"]
    rng = np.random.default_rng(3)
    n = 200
    t = Table()
    t[cols["name"]] = [f"src{i}" for i in range(n)]
    t[cols["ra_deg"]] = rng.uniform(-10, 10, n) % 360
    t[cols["dec_deg"]] = rng.uniform(-37, -17, n)
    flux = rng.uniform(0.01, 10, n)
    flux[5] = np.nan  # a bad row the loader must drop
    t[cols["flux_jy"]] = flux
    t[cols["alpha"]] = rng.normal(-0.8, 0.1, n)
    t[cols["major_arcsec"]] = np.where(rng.uniform(size=n) < 0.2, 120.0, 0.0)
    t[cols["minor_arcsec"]] = np.where(t[cols["major_arcsec"]] > 0, 60.0, 0.0)
    t[cols["pa_deg"]] = rng.uniform(0, 180, n)
    path = tmp_path / "synthetic_catalogue.fits"
    t.write(path)
    return path
