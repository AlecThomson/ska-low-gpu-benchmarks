"""Task 2: sky-model visibility prediction.

dp3 / hyperdrive  predict + subtract the n_src-component model from DATA and
                  write a new MS (DP3 Predict operation=subtract vs hyperdrive
                  vis-subtract): the same predict-dominated workload, the
                  same I/O, CPU vs GPU.
oskar             pure simulation (OSKAR's own station beam): CPU vs GPU.
                  Only for beam in {none, analytic}, OSKAR's closest models.
"""

from __future__ import annotations

import sys

from . import (
    RunSpec,
    base_params,
    beam_data_placeholder,
    beam_names,
    hyperbeam_variants,
    hyperdrive_container,
)

TASK = "predict"


def _dp3(cfg, point, ds) -> RunSpec:
    names = beam_names(cfg, point["beam"])
    argv = [
        "DP3",
        "msin={ms}",
        "msin.datacolumn=DATA",
        "msout={out}/sub.ms",
        "msout.overwrite=true",
        "steps=[predict]",
        "numthreads={threads}",
        f"predict.sourcedb={{sky_dir}}/cal_{point['n_src']}.skymodel",
        "predict.operation=subtract",
    ]
    if names.get("everybeam"):
        argv += [
            "predict.usebeammodel=true",
            "predict.beammode=default",
            f"predict.elementmodel={names['everybeam']}",
            f"predict.beam_interval={(cfg.tools.get('beam_cadence') or {}).get('time_interval_s', 120)}",
        ]
        data = beam_data_placeholder(point["beam"])
        if data:  # the EEP grid file or the FEKO directory, not EveryBeam's default
            argv += [f"predict.coefficients_path={data}"]
        argv += [str(a).replace("ddecal.", "predict.") for a in (cfg.tools.get("dp3_beam_args") or [])]
    return RunSpec(
        task=TASK,
        tool="dp3",
        device="cpu",
        params=base_params(point, ds),
        argv=argv,
        container="astron",
        dataset=ds.name,
        parser="dp3",
        setup=[["rm", "-rf", "{out}/sub.ms"]],
        validate={"kind": "exists", "paths": ["{out}/sub.ms/table.dat"]},
    )


def _hyperdrive(cfg, point, ds, device, variant) -> RunSpec:
    names = beam_names(cfg, point["beam"])
    argv = [
        "hyperdrive",
        "vis-subtract",
        "-d",
        "{ms}",
        "-s",
        f"{{sky_dir}}/srclist_cal_{point['n_src']}.yaml",
        "-n",
        str(point["n_src"]),
        "--veto-threshold",
        "0",
        "--source-dist-cutoff",
        "180",
        "-o",
        "{out}/sub.ms",
        "--no-progress-bars",
    ]
    if names.get("hyperdrive") is None:
        argv += ["--no-beam"]
    else:
        argv += ["--beam-type", names["hyperdrive"]]
        data = beam_data_placeholder(point["beam"])
        if data:
            argv += ["--beam-file", data]
    # No --cpu: CPU runs use the cpu image, built without CUDA, where hyperdrive has no
    # --cpu flag (it exists only with the cuda/hip features) and always models on the CPU.
    argv += [str(a) for a in (cfg.tools.get("hyperdrive_extra_args") or [])]
    return RunSpec(
        task=TASK,
        tool="hyperdrive",
        device=device,
        params=base_params(point, ds),
        argv=argv,
        container=hyperdrive_container(variant),
        dataset=ds.name,
        variant=variant,
        parser="hyperdrive",
        setup=[["rm", "-rf", "{out}/sub.ms"]],
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/sub.ms/table.dat"]},
    )


def _oskar(cfg, point, ds, device) -> RunSpec:
    gpu = device == "gpu"
    return RunSpec(
        task=TASK,
        tool="oskar",
        device=device,
        params=base_params(point, ds),
        argv=["oskar_sim_interferometer", "{out}/predict.ini"],
        container="oskar",
        dataset=None,  # OSKAR reads only the telescope model and sky
        parser="oskar",
        setup=[
            [
                sys.executable,
                "-m",
                "sksgpu.cli",
                "oskar-ini",
                "--dataset-params",
                f"{ds.variant}:{point['bandwidth_hz']}:{point['duration_s']}",
                "--sky",
                f"{{sky_dir}}/cal_{point['n_src']}.osm",
                "--ms",
                "{out}/predict.ms",
                "--beam",
                point["beam"],
                "--gpu" if gpu else "--cpu",
                "-o",
                "{out}/predict.ini",
            ],
            ["rm", "-rf", "{out}/predict.ms"],
        ],
        use_gpu=gpu,
        validate={"kind": "exists", "paths": ["{out}/predict.ms/table.dat"]},
    )


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = []
    for dev in device_list:
        if dev == "cpu":
            out.append(_dp3(cfg, point, ds))
        for variant in hyperbeam_variants(cfg):
            out.append(_hyperdrive(cfg, point, ds, dev, variant))
        if point["beam"] in ("none", "analytic"):
            out.append(_oskar(cfg, point, ds, dev))
    return out
