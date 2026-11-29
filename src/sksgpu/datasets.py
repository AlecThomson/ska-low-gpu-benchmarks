"""Datasets (simulated Measurement Sets) and their sizes.

A dataset is fixed by (array variant, bandwidth, duration). The channel width
and integration time come from the smearing rule (averaging.py), so n_chan and
n_time follow per variant. The array summary (stations, longest baseline) is
cached in ``<archive>/arrays/<variant>.stations.json``, so planning doesn't need
ska-ost-array-config once the arrays have been built.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .averaging import averaging_from_config
from .telescope import ArrayModel, build_array


@dataclass(frozen=True)
class ArraySummary:
    variant: str
    n_station: int
    n_baseline: int
    max_baseline_m: float
    n_substation: int
    elements_mean: float

    @classmethod
    def from_model(cls, model: ArrayModel) -> ArraySummary:
        enu = np.array([s.enu_m for s in model.stations])
        d = enu[:, None, :2] - enu[None, :, :2]
        n_el = [s.n_elements for s in model.stations]
        return cls(
            variant=model.name,
            n_station=model.n_station,
            n_baseline=model.n_baseline,
            max_baseline_m=float(np.hypot(d[..., 0], d[..., 1]).max()) if len(enu) > 1 else 0.0,
            n_substation=sum(s.is_substation for s in model.stations),
            elements_mean=float(np.mean(n_el)) if n_el else 0.0,
        )


def array_json_path(archive: Path | None, variant: str) -> Path | None:
    if archive is None or "${" in str(archive):
        return None
    return Path(archive) / "arrays" / f"{variant}.stations.json"


@lru_cache(maxsize=64)
def _summary_cached(variant: str, array_cfg_key: str, archive: str | None) -> ArraySummary:
    import json

    array_cfg = json.loads(array_cfg_key)
    path = array_json_path(Path(archive) if archive else None, variant)
    if path is not None and path.exists():
        return ArraySummary.from_model(ArrayModel.load_json(path))
    return ArraySummary.from_model(build_array(array_cfg, variant))


def array_summary(array_cfg: dict, variant: str, archive: Path | None = None) -> ArraySummary:
    import json

    return _summary_cached(variant, json.dumps(array_cfg, sort_keys=True), str(archive) if archive else None)


@dataclass(frozen=True)
class Dataset:
    variant: str
    n_station: int
    n_baseline: int
    max_baseline_m: float
    n_chan: int
    n_time: int
    channel_width_hz: float
    integration_s: float
    start_freq_hz: float
    channel_factor: int
    time_factor: int
    bandwidth_loss: float
    time_loss: float

    @property
    def name(self) -> str:
        return f"{self.variant}_ch{self.n_chan}_t{self.n_time}"

    @property
    def bandwidth_hz(self) -> float:
        return self.n_chan * self.channel_width_hz

    @property
    def duration_s(self) -> float:
        return self.n_time * self.integration_s

    @property
    def n_vis(self) -> int:
        """Visibilities per polarisation (baselines x channels x timesteps)."""
        return self.n_baseline * self.n_chan * self.n_time

    def size_bytes(self, extra_data_columns: int = 1) -> int:
        """Rough MS size: DATA (+ extra data columns, e.g. MODEL_DATA) + FLAG + per-row metadata."""
        rows = self.n_baseline * self.n_time
        per_row_data = self.n_chan * 4 * 8  # complex64, 4 correlations
        per_row_flag = self.n_chan * 4
        per_row_meta = 160  # UVW, TIME, ANTENNA1/2, WEIGHT, SIGMA, ...
        return int(rows * (per_row_data * (1 + extra_data_columns) + per_row_flag + per_row_meta))

    def params(self) -> dict:
        d = asdict(self)
        d.update(
            name=self.name,
            bandwidth_hz=self.bandwidth_hz,
            duration_s=self.duration_s,
            n_vis=self.n_vis,
            size_gb=self.size_bytes() / 1e9,
        )
        return d


def resolve_dataset(cfg, point: dict) -> Dataset:
    """Turn a sweep point (array, bandwidth_hz, duration_s) into a concrete dataset."""
    archive = cfg.storage.get("archive")
    summ = array_summary(cfg.array, point["array"], Path(archive) if archive else None)
    bw = float(point["bandwidth_hz"])
    av = averaging_from_config(cfg.observation, max(summ.max_baseline_m, 1.0), bw)
    n_chan = max(1, round(bw / av.channel_width_hz))
    n_time = max(1, round(float(point["duration_s"]) / av.integration_s))
    return Dataset(
        variant=point["array"],
        n_station=summ.n_station,
        n_baseline=summ.n_baseline,
        max_baseline_m=summ.max_baseline_m,
        n_chan=int(n_chan),
        n_time=int(n_time),
        channel_width_hz=av.channel_width_hz,
        integration_s=av.integration_s,
        start_freq_hz=float(cfg.observation["frequency"]["start_hz"]),
        channel_factor=av.channel_factor,
        time_factor=av.time_factor,
        bandwidth_loss=av.bandwidth_loss,
        time_loss=av.time_loss,
    )


def human_bytes(n: float) -> str:
    if n <= 0:
        return "0 B"
    units = ["B", "kB", "MB", "GB", "TB"]
    i = min(int(math.log(n, 1000)), len(units) - 1)
    return f"{n / 1000**i:.1f} {units[i]}"
