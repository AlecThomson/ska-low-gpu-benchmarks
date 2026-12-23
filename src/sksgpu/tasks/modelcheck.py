"""Task (smoke tier): does DP3's predicted sky match the simulation, per baseline type?

In tier S the simulated sky is exactly the calibration model and there is no
noise, so the true model visibilities are the data with the simulated gains
divided out: V = G_p^-1 D G_q^-H. DP3 predicts the same model (operation=
replace, into a copy of the MS) and the check compares the two for full-full,
full-substation and substation-substation baselines (``model_vs_truth`` in
:mod:`sksgpu.validate`). hyperdrive needs no such check: its calibrations
recover the simulated gains.
"""

from __future__ import annotations

from . import RunSpec, base_params, beam_data_placeholder, beam_names, dp3_beam_interval
from .calibrate import gains_gate

TASK = "model"


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    if "cpu" not in device_list:
        return []
    names = beam_names(cfg, point["beam"])
    argv = [
        "DP3",
        "msin={ms}",
        "msin.datacolumn=DATA",
        "msout={out}/model.ms",
        "msout.overwrite=true",
        "steps=[predict]",
        "numthreads={threads}",
        f"predict.sourcedb={{sky_dir}}/cal_{point['n_src']}.skymodel",
        "predict.operation=replace",
    ]
    if names.get("everybeam"):
        argv += [
            "predict.usebeammodel=true",
            "predict.beammode=default",
            f"predict.elementmodel={names['everybeam']}",
            f"predict.beam_interval={dp3_beam_interval(cfg, point):g}",
        ]
        data = beam_data_placeholder(point["beam"])
        if data:
            argv += [f"predict.coefficients_path={data}"]
    return [
        RunSpec(
            task=TASK,
            tool="dp3",
            device="cpu",
            # "check" versions what is compared (2: all four correlations), so a
            # changed check runs again instead of resuming as done.
            params={**base_params(point, ds), "check": 2},
            argv=argv,
            container="astron",
            dataset=ds.name,
            stage_factor=2.0,  # the dataset + the copy it writes
            parser="dp3",
            setup=[["rm", "-rf", "{out}/model.ms"]],
            validate={
                "kind": "model_vs_truth",
                "model": "{out}/model.ms",
                "data": "{ms}",
                "truth": "{gains_truth}",
                "gate": gains_gate(cfg, point),  # only the simulation's beam can match
            },
        )
    ]
