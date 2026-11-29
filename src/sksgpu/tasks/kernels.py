"""Task 4c: in-memory w-gridder kernels, ducc0 (CPU) vs ska-sdp-func (GPU).

Same algorithm (w-stacking / "wgridder") on both devices, with the data
already in memory, so this isolates the kernel from MS I/O. The script is
``python -m sksgpu.kernels``, run inside the python container with the repo on
PYTHONPATH.
"""

from __future__ import annotations

from . import RunSpec, base_params

TASK = "kernel"


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    out = []
    impls = {"cpu": "ducc0", "gpu": "ska-sdp-func"}
    for dev in device_list:
        impl = impls[dev]
        argv = [
            "python",
            "-m",
            "sksgpu.kernels",
            "--ms",
            "{ms}",
            "--impl",
            impl,
            "--size",
            str(point["image_size"]),
            "--scale-arcsec",
            str(point["pixel_scale_arcsec"]),
            "--epsilon",
            str(point.get("epsilon", 1e-4)),
            "--threads",
            "{threads}",
            "--repeats",
            "3",
        ]
        out.append(
            RunSpec(
                task=TASK,
                tool=impl,
                device=dev,
                params=base_params(point, ds),
                argv=argv,
                container="python",
                dataset=ds.name,
                parser="json",
                env={"PYTHONPATH": "{repo}/src"},
                use_gpu=dev == "gpu",
            )
        )
    return out
