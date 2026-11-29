from __future__ import annotations

import math

import pytest

from sksgpu.averaging import (
    NATIVE_CHANNEL_HZ,
    NATIVE_DUMP_S,
    choose_averaging,
    sinc_inverse,
    smearing_loss_bandwidth,
    smearing_loss_time,
)
from sksgpu.config import Config, ConfigError, deep_merge, expand_env, numeric_strings


def test_config_loads_and_validates(cfg):
    assert "smoke" in cfg.array["variants"]
    assert cfg.tier("S")["reference"]["array"] == "smoke"
    assert cfg.cluster["cpu"]["cpus_per_task"] > 0


def test_validation_catches_bad_variant(cfg):
    bad = cfg.with_overrides({"sizes": {"tiers": {"S": {"reference": {"array": "nope"}}}}})
    with pytest.raises(ConfigError, match="not a variant"):
        bad.validate()


def test_numeric_string_guard():
    assert numeric_strings({"a": "1.28e6"})
    assert not numeric_strings({"a": 1.28e6, "ref": "0051b175e42b1f"})


def test_expand_env(monkeypatch):
    monkeypatch.setenv("FOO", "/x")
    assert expand_env({"a": ["${FOO}/y", "${UNSET_VAR_XYZ}"]}) == {"a": ["/x/y", "${UNSET_VAR_XYZ}"]}


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_sinc_inverse():
    x = sinc_inverse(0.99)
    assert math.isclose(math.sin(x) / x, 0.99, rel_tol=1e-9)


def test_averaging_respects_loss_and_native_multiples():
    av = choose_averaging(max_baseline_m=64805, freq_max_hz=141e6, max_loss=0.01)
    assert av.channel_factor >= 1 and av.time_factor >= 1
    assert math.isclose(av.channel_width_hz, av.channel_factor * NATIVE_CHANNEL_HZ)
    assert math.isclose(av.integration_s, av.time_factor * NATIVE_DUMP_S)
    assert av.bandwidth_loss <= 0.01 + 1e-12
    assert av.time_loss <= 0.01 + 1e-12
    # AA2's 65 km baselines allow only a couple of fine channels and ~1 dump.
    assert av.channel_factor <= 3 and av.time_factor <= 2


def test_shorter_array_averages_more():
    long = choose_averaging(64805, 141e6)
    short = choose_averaging(5000, 141e6)
    assert short.channel_width_hz > long.channel_width_hz
    assert short.integration_s >= long.integration_s


def test_losses_monotonic():
    th = math.radians(1.6)
    assert smearing_loss_bandwidth(20e3, 6e4, th) > smearing_loss_bandwidth(10e3, 6e4, th)
    assert smearing_loss_time(2.0, 6e4, th, 150e6) > smearing_loss_time(1.0, 6e4, th, 150e6)


def test_config_dir_env(monkeypatch, cfg):
    monkeypatch.setenv("SKSGPU_CONFIG", str(cfg.root))
    assert Config.load().root == cfg.root
