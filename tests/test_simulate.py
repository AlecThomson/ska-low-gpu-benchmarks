from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

from sksgpu.datasets import Dataset
from sksgpu.simulate import (
    add_noise,
    apply_gains,
    enu_to_ecef_matrix,
    make_gains,
    oskar_settings,
    transit_start_time,
)

DS = Dataset("smoke", 11, 55, 10856.0, 4, 4, 70529.5, 6.795, 140e6, 13, 8, 0.0088, 0.0086)


def test_apply_gains_identity_and_known():
    rng = np.random.default_rng(0)
    rows, nchan = 6, 3
    data = (rng.standard_normal((rows, nchan, 4)) + 1j * rng.standard_normal((rows, nchan, 4))).astype(
        np.complex64
    )
    a1 = np.array([0, 0, 1, 0, 1, 2])
    a2 = np.array([1, 2, 2, 1, 2, 3])
    blk = np.zeros(rows, dtype=int)
    eye = np.tile(np.eye(2, dtype=complex), (1, 4, 1, 1))
    np.testing.assert_allclose(apply_gains(data, a1, a2, blk, eye), data, rtol=1e-6)
    g = eye.copy()
    g[0, 0] *= 2.0
    out = apply_gains(data, a1, a2, blk, g)
    np.testing.assert_allclose(out[0], 2 * data[0], rtol=1e-5)  # baseline (0,1): only p scaled
    np.testing.assert_allclose(out[2], data[2], rtol=1e-6)  # baseline (1,2): untouched


def test_make_gains_shape_and_seed():
    corr = {"seed": 7, "gain_amp_sigma": 0.1, "gain_phase_sigma_deg": 10, "leakage_sigma": 0.01}
    g1, g2 = make_gains(3, 5, corr), make_gains(3, 5, corr)
    assert g1.shape == (3, 5, 2, 2)
    np.testing.assert_array_equal(g1, g2)


def test_add_noise_rms():
    rng = np.random.default_rng(1)
    d = add_noise(np.zeros((20000, 1, 4), np.complex64), 0.5, rng)
    assert abs(np.std(d.real) - 0.5) < 0.01


def test_transit_start_time_centres_transit():
    lon = 116.7644
    start = transit_start_time(0.0, lon, "2027-06-01", 3600)
    mid = Time(start) + 1800 * u.s
    lst = mid.sidereal_time("apparent", longitude=lon * u.deg).deg
    assert min(abs(lst - 0.0), abs(lst - 360.0)) < 0.05


def test_oskar_settings_contents(tmp_path, cfg):
    text = oskar_settings(
        cfg.observation,
        DS,
        tmp_path / "t.tm",
        tmp_path / "s.osm",
        tmp_path / "o.ms",
        "2027-06-01T01:00:00.000",
    )
    for key in (
        "num_channels=4",
        "num_time_steps=4",
        "correlation_type=Cross-correlations",
        "use_gpus=true",
        "ms_filename=",
    ):
        assert key in text
    # OSKAR wants the centre of the first channel.
    assert f"start_frequency_hz={140e6 + DS.channel_width_hz / 2:.6f}" in text


def test_enu_to_ecef_matrix_orthonormal_and_up():
    loc = EarthLocation.from_geodetic(116.76 * u.deg, -26.82 * u.deg, 377 * u.m)
    m = enu_to_ecef_matrix(116.76, -26.82)
    np.testing.assert_allclose(m.T @ m, np.eye(3), atol=1e-12)
    up = np.array([loc.x.value, loc.y.value, loc.z.value])
    up /= np.linalg.norm(up)
    assert m[:, 2] @ up > 0.99
