"""Task 4a/4b/4d: gridding and degridding with WSClean.

    gridding    wsclean -niter 0 (dirty image): wgridder (CPU), IDG cpu / gpu / hybrid
    clean       wsclean with a fixed number of major cycles (the same gridders)
    degridding  wsclean -predict from a model image: same gridders
    aterm       IDG gridding with EveryBeam a-terms (-grid-with-beam): IDG cpu / gpu

Timings come from WSClean's own "Inversion" / "Prediction" figures as well as
wall time. The degridding model image is made (untimed) by a quick wgridder
dirty image in the run's setup.
"""

from __future__ import annotations

from . import RunSpec, base_params

GRIDDERS = {
    # (tool label, device): wsclean args
    ("wsclean-wgridder", "cpu"): ["-gridder", "wgridder"],
    ("wsclean-idg", "cpu"): ["-gridder", "idg", "-idg-mode", "cpu"],
    ("wsclean-idg", "gpu"): ["-gridder", "idg", "-idg-mode", "gpu"],
    ("wsclean-idg-hybrid", "gpu"): ["-gridder", "idg", "-idg-mode", "hybrid"],
}


def _common(point: dict, wgridder: bool = True) -> list[str]:
    n = int(point["image_size"])
    args = [
        "-size",
        str(n),
        str(n),
        "-scale",
        f"{point['pixel_scale_arcsec']}asec",
        "-pol",
        "I",
        "-weight",
        "natural",
        "-data-column",
        "DATA",
        "-j",
        "{threads}",
        "-log-time",
        # Temporary files (the reordered visibilities) next to the staged copy, on the
        # same disk the run was sized for, not the run's working directory.
        "-temp-dir",
        "{temp_dir}",
    ]
    if point.get("maxuv_lambda"):
        args += ["-maxuv-l", str(point["maxuv_lambda"])]
    if wgridder and point.get("epsilon"):
        args += ["-wgridder-accuracy", str(point["epsilon"])]
    return args


def _grid(point, ds, tool, device, gargs) -> RunSpec:
    return RunSpec(
        task="gridding",
        tool=tool,
        stage_factor=2.0,  # the dataset + WSClean's reordered copy
        device=device,
        params=base_params(point, ds),
        argv=[
            "wsclean",
            "-name",
            "{out}/img",
            "-niter",
            "0",
            *gargs,
            *_common(point, "wgridder" in gargs),
            "{ms}",
        ],
        container="astron",
        dataset=ds.name,
        parser="wsclean",
        setup=[["bash", "-c", "rm -f {out}/img-*.fits"]],
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/img-dirty.fits"]},
    )


def _degrid(point, ds, tool, device, gargs) -> RunSpec:
    common = _common(point, "wgridder" in gargs)
    make_model = (
        "wsclean -name {out}/img -niter 0 -gridder wgridder "
        + " ".join(_common(point))
        + " {ms} > {out}/setup.log 2>&1 && cp {out}/img-dirty.fits {out}/img-model.fits"
    )
    return RunSpec(
        task="degridding",
        tool=tool,
        stage_factor=3.0,  # + the MODEL_DATA it writes
        device=device,
        params=base_params(point, ds),
        argv=["wsclean", "-predict", "-name", "{out}/img", *gargs, *common, "{ms}"],
        container="astron",
        dataset=ds.name,
        parser="wsclean",
        # Untimed: build the model image once per repeat (cheap wgridder run).
        setup=[["bash", "-c", f"test -f {{out}}/img-model.fits || ({make_model})"]],
        setup_in_container=True,
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/img-model.fits"]},
    )


def _aterm(cfg, point, ds, device) -> RunSpec:
    mode = "gpu" if device == "gpu" else "cpu"
    argv = [
        "wsclean",
        "-name",
        "{out}/img",
        "-niter",
        "0",
        "-gridder",
        "idg",
        "-idg-mode",
        mode,
        "-grid-with-beam",
        "-beam-aterm-update",
        str((cfg.tools.get("beam_cadence") or {}).get("time_interval_s", 120)),
        # No -beam-model: WSClean 3.8 accepts only Hamaker, Lobes, OskarDipole
        # and OskarSphericalWave there, and for an OSKAR telescope EveryBeam's
        # default is oskar_dipole_cos, the analytic beam (the planner skips the
        # others).
        *_common(point, wgridder=False),
        "{ms}",
    ]
    return RunSpec(
        task="gridding_aterm",
        tool="wsclean-idg-aterm",
        stage_factor=2.0,
        device=device,
        params=base_params(point, ds),
        argv=argv,
        container="astron",
        dataset=ds.name,
        parser="wsclean",
        setup=[["bash", "-c", "rm -f {out}/img-*.fits"]],
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/img-dirty.fits"]},
    )


def _clean(cfg, point, ds, tool, device, gargs, variant: str = "release") -> RunSpec:
    """A real clean: a fixed number of major cycles, each gridding the residuals and
    degridding the model, in one WSClean run, so fixed costs (reading and reordering the
    data, compiling IDG's GPU kernels) are spread over many passes, as in a pipeline.
    The minor cycles (deconvolution) run on the CPU whatever the gridder; WSClean
    reports their time apart (deconvolution_s). Images larger than
    ``clean.parallel_deconvolution`` are deconvolved as parallel sub-images (as a
    pipeline would); otherwise Radler's minor loop runs on one core.

    ``variant="gpu-node"``: a CPU gridder run on a GPU node (the host control), so
    GPU and CPU gridders can be compared on the same host: the same GPU image and
    WSClean build as the GPU runs, with a CPU gridder selected."""
    c = cfg.tools.get("clean") or {}
    niter, nmiter, mgain = (
        int(c.get("niter", 10000)),
        int(c.get("major_cycles", 5)),
        float(c.get("mgain", 0.8)),
    )
    params = {**base_params(point, ds), "niter": niter, "major_cycles": nmiter, "mgain": mgain}
    pdec = int(c.get("parallel_deconvolution", 0) or 0)
    extra = []
    if pdec and int(point["image_size"]) > pdec:
        # Recorded only where it applies: smaller images run exactly as before.
        params["parallel_deconvolution"] = pdec
        extra = ["-parallel-deconvolution", str(pdec)]
    return RunSpec(
        task="clean",
        tool=tool,
        stage_factor=3.0,  # + the model and its reordered copy
        device=device,
        variant=variant,
        params=params,
        argv=[
            "wsclean",
            "-name",
            "{out}/img",
            # Up to `major_cycles` major cycles, each cleaning the peak down by mgain;
            # niter is high enough that the major-cycle cap is what stops it.
            "-niter",
            str(niter),
            "-nmiter",
            str(nmiter),
            "-mgain",
            str(mgain),
            *extra,
            *gargs,
            *_common(point, "wgridder" in gargs),
            "{ms}",
        ],
        container="astron",
        dataset=ds.name,
        parser="wsclean",
        setup=[["bash", "-c", "rm -f {out}/img-*.fits"]],
        # GPU-node runs all need the container's GPU flag, the host control too: the GPU
        # image's WSClean links the CUDA driver, whichever gridder it runs.
        use_gpu=device == "gpu",
        validate={"kind": "exists", "paths": ["{out}/img-image.fits"]},
    )


def clean_specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = [
        _clean(cfg, point, ds, tool, dev, gargs)
        for (tool, dev), gargs in GRIDDERS.items()
        if dev in device_list
    ]
    if "gpu" in device_list:
        # Host control: the CPU gridders again, on a GPU node (in the GPU array).
        out += [
            _clean(cfg, point, ds, tool, "gpu", gargs, variant="gpu-node")
            for (tool, dev), gargs in GRIDDERS.items()
            if dev == "cpu"
        ]
    return out


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = []
    for (tool, dev), gargs in GRIDDERS.items():
        if dev in device_list:
            out.append(_grid(point, ds, tool, dev, gargs))
            out.append(_degrid(point, ds, tool, dev, gargs))
    return out


def aterm_specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    if point["beam"] == "none":
        return []
    return [_aterm(cfg, point, ds, dev) for dev in device_list]
