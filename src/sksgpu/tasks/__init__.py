"""Benchmark task definitions.

Each task module exposes ``specs(cfg, point, ds) -> list[RunSpec]``: the runs
(tool x device x variant) for one sweep point on one dataset. Argument
templates use these placeholders, filled in by the runner at execution time:

    {ms}           staged dataset (Measurement Set)
    {gains_truth}  true gains for the dataset (npz)
    {sky_dir}      directory holding the per-N sky models (see `sksgpu sky`)
    {feko_dir}     SKA-Low FEKO spherical-wave coefficients (EveryBeam coeffs/skalow)
    {eep_grid_file} SKA-Low gridded EEP file
    {repo}         this repository (scripts, PYTHONPATH inside containers)
    {out}          per-run output directory (also the working directory)
    {threads}      threads for this run
"""

from __future__ import annotations

from ..runner import RunSpec

PARAM_KEYS = (
    "array",
    "bandwidth_hz",
    "duration_s",
    "n_src",
    "beam",
    "image_size",
    "pixel_scale_arcsec",
    "maxuv_lambda",
    "epsilon",
    "n_dir",
)


def base_params(point: dict, ds, keys=PARAM_KEYS) -> dict:
    """The parameters recorded with a run: the sweep point plus dataset-derived sizes."""
    p = {k: point[k] for k in keys if k in point}
    p.update(
        dataset=ds.name,
        n_station=ds.n_station,
        n_baseline=ds.n_baseline,
        max_baseline_m=round(ds.max_baseline_m, 1),
        n_chan=ds.n_chan,
        n_time=ds.n_time,
        n_vis=ds.n_vis,
        channel_width_hz=round(ds.channel_width_hz, 3),
        integration_s=round(ds.integration_s, 6),
    )
    return p


def beam_names(cfg, beam: str) -> dict:
    models = cfg.tools.get("beam_models") or {}
    if beam not in models:
        raise KeyError(f"beam model {beam!r} not in tools.yaml beam_models")
    return models[beam] or {}


def beam_data_placeholder(beam: str) -> str | None:
    return {"eep-grid": "{eep_grid_file}", "eep-sph": "{feko_dir}"}.get(beam)


def hyperbeam_variants(cfg) -> list[str]:
    """release, plus optimised once the Phase-0b builds exist (tools.yaml)."""
    v = (cfg.tools.get("versions") or {}).get("hyperbeam_variant", "release")
    return ["release", "optimised"] if v == "both" else [v]


def hyperdrive_container(variant: str) -> str:
    return "hyperdrive_opt" if variant == "optimised" else "hyperdrive"


def devices(selected: str | None) -> list[str]:
    return ["cpu", "gpu"] if selected in (None, "all") else [selected]


__all__ = ["RunSpec", "base_params", "beam_names", "devices"]


def dp3_beam_interval(cfg, point: dict) -> float:
    """DP3's beam_interval: the shared cadence (beam_cadence.time_interval_s), but no
    longer than the observation. DP3 evaluates the beam at the middle of each interval,
    so an interval longer than the data would put it after the observation ends;
    hyperdrive evaluates it at the middle of each timeblock (at most the whole data)."""
    cadence = float((cfg.tools.get("beam_cadence") or {}).get("time_interval_s", 120))
    duration = point.get("duration_s")
    return min(cadence, float(duration)) if duration else cadence
