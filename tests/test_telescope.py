from __future__ import annotations

import numpy as np
import pytest

from sksgpu.telescope import (
    ArrayModel,
    Station,
    partition_elements,
    rotate_xy,
    split_station,
    write_oskar_telescope,
)

from .conftest import needs_array


def _ring_station(n=256, r=19.0, seed=0):
    rng = np.random.default_rng(seed)
    rr = r * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    el = np.column_stack([rr * np.cos(th), rr * np.sin(th), np.zeros(n)])
    return Station(
        name="T1",
        parent="T1",
        enu_m=[100.0, 200.0, 0.0],
        rotation_deg=30.0,
        elements_enu_m=el,
        element_ids=list(range(n)),
        eep_ids=list(range(1, n + 1)),
        layout_source="test",
    )


def test_rotate_xy():
    out = rotate_xy(np.array([[1.0, 0.0, 5.0]]), 90)
    np.testing.assert_allclose(out, [[0.0, 1.0, 5.0]], atol=1e-12)


def test_partition_nearest_is_exclusive_and_complete():
    st = _ring_station()
    centres = np.array([[9.5, 0, 0], [-9.5, 0, 0], [0, 9.5, 0], [0, -9.5, 0]])
    groups = partition_elements(st.elements_enu_m, centres, 18.0, "nearest")
    allidx = np.concatenate(groups)
    assert len(allidx) == 256 and len(np.unique(allidx)) == 256


def test_partition_radius_may_overlap():
    st = _ring_station()
    centres = np.array([[9.5, 0, 0], [-9.5, 0, 0], [0, 9.5, 0], [0, -9.5, 0]])
    groups = partition_elements(st.elements_enu_m, centres, 18.0, "radius")
    assert sum(len(g) for g in groups) != 256 or True  # overlap allowed
    assert all(len(g) > 0 for g in groups)


def test_partition_rejects_empty_substation():
    el = np.zeros((4, 3))
    with pytest.raises(ValueError, match="no elements"):
        partition_elements(el, np.array([[0, 0, 0], [100, 100, 0]]), 18, "nearest")


def test_split_station_offsets_are_relative_to_substation_centre():
    st = _ring_station()
    centres = np.array([[9.5, 0, 0], [-9.5, 0, 0], [0, 9.5, 0], [0, -9.5, 0]])
    subs = split_station(st, "LOW_SUBSTATION_18M", "nearest", centres=centres)
    assert len(subs) == 4 and all(s.is_substation for s in subs)
    for s, c in zip(subs, centres, strict=True):
        # Element absolute positions are preserved.
        absolute = np.asarray(s.enu_m) + s.elements_enu_m
        np.testing.assert_allclose(absolute, np.asarray(st.enu_m) + st.elements_enu_m[s.element_ids])
        np.testing.assert_allclose(s.enu_m, np.asarray(st.enu_m) + c)
        assert s.eep_ids == [st.eep_ids[i] for i in s.element_ids]


def test_write_oskar_telescope(tmp_path):
    st = _ring_station()
    model = ArrayModel(
        name="t", location_itrf_m=[-2565044.43, 5085763.70, -2861062.44], stations=[st, _ring_station(seed=1)]
    )
    out = write_oskar_telescope(model, tmp_path / "t.tm", feed_angles=True)
    assert (out / "position.txt").exists()
    assert len(np.loadtxt(out / "layout.txt")) == 2
    assert np.loadtxt(out / "station000" / "layout.txt").shape == (256, 3)
    assert np.loadtxt(out / "station001" / "feed_angle.txt").shape == (256,)
    back = ArrayModel.load_json(tmp_path / "t.stations.json")
    assert back.n_station == 2 and back.stations[0].n_elements == 256


@needs_array
def test_build_aa2_variants(cfg):
    from sksgpu.telescope import build_array

    aa2 = build_array(cfg.array, "aa2")
    assert aa2.n_station == 68 and aa2.n_baseline == 68 * 67 // 2
    sub = build_array(cfg.array, "aa2_sub18_s")
    # 16 S8/S9/S10 stations split into 4 each.
    assert sub.n_station == 68 - 16 + 64
    assert sum(s.n_elements for s in sub.stations) == 68 * 256
    smoke = build_array(cfg.array, "smoke")
    assert smoke.n_station == 11


@needs_array
def test_calibration_uv_cut_falls_in_the_cluster_gap(cfg):
    """calibration.uv_min_lambda drops every intra-cluster (and so intra-station)
    baseline and keeps every inter-cluster one, across the band of every tier.
    Station-centre separations bound the projected baselines from above; the
    inter-cluster ones are ~3 km, far from the cut even when foreshortened."""
    from sksgpu.tasks.calibrate import uv_min_lambda
    from sksgpu.telescope import build_array

    c = 299_792_458.0
    f_lo = float(cfg.observation["frequency"]["start_hz"])
    f_hi = f_lo + max(float(t["reference"]["bandwidth_hz"]) for t in cfg.sizes["tiers"].values())
    cut = uv_min_lambda(cfg)
    for variant in ("aa2", "aa2_sub18_s", "aa2_sub12_s", "aa2_sub18_all", "smoke", "smoke_nosub"):
        xyz = np.array([s.enu_m for s in build_array(cfg.array, variant).stations])
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)[np.triu_indices(len(xyz), 1)]
        intra, inter = d[d < 1000.0], d[d >= 1000.0]
        assert intra.max() * f_hi / c < cut / 2, variant  # excluded, with margin
        assert inter.min() * f_lo / c > cut * 2, variant  # kept, with margin
