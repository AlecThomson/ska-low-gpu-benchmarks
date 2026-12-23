"""Task 2: sky-model visibility prediction.

dp3 / hyperdrive  predict + subtract the n_src-component model from DATA and
                  write a new MS (DP3 Predict operation=subtract vs hyperdrive
                  vis-subtract): the same predict-dominated workload, the
                  same I/O, CPU vs GPU.

OSKAR isn't timed here: simulating from scratch isn't the pipeline's
predict-and-subtract. It only simulates the datasets (`sksgpu sim`).
"""

from __future__ import annotations

from . import (
    RunSpec,
    base_params,
    beam_data_placeholder,
    beam_names,
    dp3_beam_interval,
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
            f"predict.beam_interval={dp3_beam_interval(cfg, point):g}",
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
        stage_factor=2.0,  # the dataset + the copy it writes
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
        container="hyperdrive",
        dataset=ds.name,
        stage_factor=2.0,  # the dataset + the copy it writes
        variant=variant,
        parser="hyperdrive",
        setup=[["rm", "-rf", "{out}/sub.ms"]],
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/sub.ms/table.dat"]},
    )


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = []
    for dev in device_list:
        if dev == "cpu":
            out.append(_dp3(cfg, point, ds))
        out.append(_hyperdrive(cfg, point, ds, dev, "release"))  # kept in the run id as before
    return out
