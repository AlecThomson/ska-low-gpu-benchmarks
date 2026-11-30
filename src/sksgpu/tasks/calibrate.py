"""Task 1: DI calibration against a sky model, with the SKA-Low beam.

Pairs (same MS, same sky model file with exactly n_src components, same
solution interval, iteration limits and beam model):

    dp3-gaincal GainCal (StEFCal), CPU only: DP3's classic DI solver, with the
                same predict and beam code as DDECal (a second DP3 comparator)
    dp3         DDECal, CPU only             (beam via EveryBeam). DP3's CUDA
                solver (diagonal only, usegpu=true) didn't recover the simulated
                gains in the smoke test, so DP3 isn't run on the GPU.
    hyperdrive  di-calibrate --cpu / GPU     (native SKA-Low beam via hyperbeam)
    hyperdrive-everybeam  di-calibrate with --beam-type everybeam (control: same
                beam code as DP3, so differences are predict/solve, not beam)

With beam=none both tools run without a beam (pure predict + solve).
"""

from __future__ import annotations

from . import (
    RunSpec,
    base_params,
    beam_data_placeholder,
    beam_names,
    dp3_beam_interval,
    hyperbeam_variants,
    hyperdrive_container,
)

TASK = "calibrate"
# Versions the gain check (2: also judged by how well the gains reproduce the data),
# so a changed check judges the runs again instead of resuming them as done.
CHECK = 3  # 3: with the shared uv-cut (calibration.uv_min_lambda)


def uv_min_lambda(cfg) -> float:
    """The shortest baseline every calibrator uses, in wavelengths (calibration.uv_min_lambda)."""
    return float((cfg.tools.get("calibration") or {}).get("uv_min_lambda", 250))


def gains_gate(cfg, point) -> bool:
    """Whether the gains can be judged against the truth: only when calibrating with
    the beam the simulation used (OSKAR's analytic dipole, `calibration.validate_beams`).
    With another beam, or none, the solved gains absorb the beam difference."""
    beams = (cfg.tools.get("calibration") or {}).get("validate_beams") or ["analytic"]
    return point["beam"] in beams


def _dp3(cfg, point, ds, device: str) -> RunSpec:
    cal = cfg.tools.get("calibration") or {}
    beam = point["beam"]
    names = beam_names(cfg, beam)
    n = point["n_src"]
    mode = cal.get("mode", "fulljones")
    datause = "full"
    argv = [
        "DP3",
        "msin={ms}",
        "msin.datacolumn=DATA",
        "msout=.",
        "steps=[ddecal]",
        "numthreads={threads}",
        "ddecal.type=ddecal",
        f"ddecal.mode={mode}",
        f"ddecal.sourcedb={{sky_dir}}/cal_{n}.skymodel",
        "ddecal.h5parm={out}/sols.h5",
        f"ddecal.solint={cal.get('solution_interval_timesteps', 8)}",
        "ddecal.nchan=1",  # a solution per channel, as hyperdrive solves each channel
        f"ddecal.uvlambdamin={uv_min_lambda(cfg):g}",
        f"ddecal.maxiter={cal.get('max_iterations', 50)}",
        f"ddecal.tolerance={cal.get('stop_threshold', 1e-8)}",
        f"ddecal.solveralgorithm={cal.get('dp3_solver', 'directioniterative')}",
        "ddecal.usegpu=false",
        f"ddecal.datause={datause}",
        # One direction holding every component (true DI calibration).
        "ddecal.onebeamperpatch=false",
    ]
    if names.get("everybeam"):
        argv += [
            "ddecal.usebeammodel=true",
            "ddecal.beammode=default",
            f"ddecal.elementmodel={names['everybeam']}",
            # Evaluate the beam at the same cadence as hyperdrive (once per
            # timeblock), not every timestep.
            f"ddecal.beam_interval={dp3_beam_interval(cfg, point):g}",
        ]
        data = beam_data_placeholder(beam)
        if data:  # the EEP grid file or the FEKO directory, not EveryBeam's default
            argv += [f"ddecal.coefficients_path={data}"]
        argv += [str(a) for a in (cfg.tools.get("dp3_beam_args") or [])]
    return RunSpec(
        task=TASK,
        tool="dp3",
        device=device,
        params={
            **base_params(point, ds),
            "solve_mode": mode,
            "datause": datause,
            "check": CHECK,
            "uv_min_lambda": uv_min_lambda(cfg),
        },
        argv=argv,
        container="astron",
        dataset=ds.name,
        parser="dp3",
        setup=[["rm", "-rf", "{out}/sols.h5"]],
        use_gpu=device == "gpu",
        validate={
            "kind": "gains_vs_truth",
            "format": "h5parm",
            "solutions": "{out}/sols.h5",
            "truth": "{gains_truth}",
            "data": "{ms}",
            "uv_min_lambda": uv_min_lambda(cfg),
            "gate": gains_gate(cfg, point),
        },
    )


def _dp3_beam_args(cfg, point, step: str) -> list[str]:
    """DP3's beam options for a predict-based step (ddecal, gaincal, predict)."""
    names = beam_names(cfg, point["beam"])
    if not names.get("everybeam"):
        return []
    argv = [
        f"{step}.usebeammodel=true",
        f"{step}.beammode=default",
        f"{step}.elementmodel={names['everybeam']}",
        f"{step}.beam_interval={dp3_beam_interval(cfg, point):g}",
    ]
    data = beam_data_placeholder(point["beam"])
    if data:
        argv += [f"{step}.coefficients_path={data}"]
    return argv + [str(a).replace("ddecal.", f"{step}.") for a in (cfg.tools.get("dp3_beam_args") or [])]


def _dp3_gaincal(cfg, point, ds) -> RunSpec:
    """DP3's GainCal (StEFCal), the classic direction-independent solver, as a second DP3
    comparator: the same predict and beam code as DDECal, a different solver. CPU only."""
    cal = cfg.tools.get("calibration") or {}
    mode = cal.get("mode", "fulljones")
    argv = [
        "DP3",
        "msin={ms}",
        "msin.datacolumn=DATA",
        "msout=.",
        "steps=[gaincal]",
        "numthreads={threads}",
        f"gaincal.caltype={mode}",
        f"gaincal.sourcedb={{sky_dir}}/cal_{point['n_src']}.skymodel",
        "gaincal.parmdb={out}/sols.h5",  # a .h5 name makes GainCal write an h5parm
        f"gaincal.solint={cal.get('solution_interval_timesteps', 8)}",
        "gaincal.nchan=1",  # a solution per channel, as hyperdrive solves each channel
        f"gaincal.uvlambdamin={uv_min_lambda(cfg):g}",
        f"gaincal.maxiter={cal.get('max_iterations', 50)}",
        f"gaincal.tolerance={cal.get('stop_threshold', 1e-8)}",
        *_dp3_beam_args(cfg, point, "gaincal"),
    ]
    return RunSpec(
        task=TASK,
        tool="dp3-gaincal",
        device="cpu",
        params={
            **base_params(point, ds),
            "solve_mode": mode,
            "check": CHECK,
            "uv_min_lambda": uv_min_lambda(cfg),
        },
        argv=argv,
        container="astron",
        dataset=ds.name,
        parser="dp3",
        setup=[["rm", "-rf", "{out}/sols.h5"]],
        validate={
            "kind": "gains_vs_truth",
            "format": "h5parm",
            "solutions": "{out}/sols.h5",
            "truth": "{gains_truth}",
            "data": "{ms}",
            "uv_min_lambda": uv_min_lambda(cfg),
            "gate": gains_gate(cfg, point),
        },
    )


def _hyperdrive(cfg, point, ds, device: str, variant: str, everybeam: bool) -> RunSpec:
    cal = cfg.tools.get("calibration") or {}
    beam = point["beam"]
    names = beam_names(cfg, beam)
    n = point["n_src"]
    argv = [
        "hyperdrive",
        "di-calibrate",
        "-d",
        "{ms}",
        "-s",
        f"{{sky_dir}}/srclist_cal_{n}.yaml",
        "-n",
        str(n),
        "--veto-threshold",
        "0",  # keep every component, as DP3 does
        "--source-dist-cutoff",
        "180",
        "-o",
        "{out}/sols.fits",
        "--timesteps-per-timeblock",
        str(cal.get("solution_interval_timesteps", 8)),
        # The same uv-cut as DP3, replacing hyperdrive's own default (50λ).
        "--uvw-min",
        f"{uv_min_lambda(cfg):g}l",
        "--max-iterations",
        str(cal.get("max_iterations", 50)),
        "--stop-thresh",
        str(cal.get("stop_threshold", 1e-8)),
        "--min-thresh",
        str(cal.get("min_threshold", 1e-4)),
        "--no-progress-bars",
    ]
    if names.get("hyperdrive") is None:
        argv += ["--no-beam"]
    elif everybeam:
        argv += ["--beam-type", "everybeam", "--everybeam-element-model", names["everybeam"]]
        data = beam_data_placeholder(beam)
        if data:
            argv += ["--everybeam-coeff-path", data]
        knots = (cfg.tools.get("beam_cadence") or {}).get("knot_spacing_hz")
        if knots:
            argv += ["--everybeam-knot-spacing", f"{knots / 1e3:g}kHz"]
    else:
        argv += ["--beam-type", names["hyperdrive"]]
        data = beam_data_placeholder(beam)
        if data:
            argv += ["--beam-file", data]
    # No --cpu: CPU runs use the cpu image, built without CUDA, where hyperdrive has no
    # --cpu flag (it exists only with the cuda/hip features) and always models on the CPU.
    argv += [str(a) for a in (cfg.tools.get("hyperdrive_extra_args") or [])]
    return RunSpec(
        task=TASK,
        tool="hyperdrive-everybeam" if everybeam else "hyperdrive",
        device=device,
        params={**base_params(point, ds), "check": CHECK, "uv_min_lambda": uv_min_lambda(cfg)},
        argv=argv,
        container=hyperdrive_container(variant),
        dataset=ds.name,
        variant=variant,
        parser="hyperdrive",
        setup=[["rm", "-f", "{out}/sols.fits"]],
        use_gpu=device == "gpu",
        validate={
            "kind": "gains_vs_truth",
            "format": "hyperdrive",
            "solutions": "{out}/sols.fits",
            "truth": "{gains_truth}",
            "data": "{ms}",
            "uv_min_lambda": uv_min_lambda(cfg),
            "gate": gains_gate(cfg, point),
        },
    )


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = []
    for dev in device_list:
        if dev == "cpu":  # DP3 is CPU only (see the module docstring)
            out.append(_dp3(cfg, point, ds, dev))
            out.append(_dp3_gaincal(cfg, point, ds))
        for variant in hyperbeam_variants(cfg):
            out.append(_hyperdrive(cfg, point, ds, dev, variant, everybeam=False))
        if point["beam"] != "none":
            out.append(_hyperdrive(cfg, point, ds, dev, "release", everybeam=True))
    return out
