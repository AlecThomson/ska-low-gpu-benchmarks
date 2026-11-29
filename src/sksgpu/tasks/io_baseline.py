"""Task 0: I/O baseline. Read the whole DATA column with DP3 and do nothing else.

Every other task's time on the same dataset can be compared with this to see
how much of it is reading the MS.
"""

from __future__ import annotations

from . import RunSpec, base_params

TASK = "io"


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    if "cpu" not in device_list:
        return []
    return [
        RunSpec(
            task=TASK,
            tool="dp3-read",
            device="cpu",
            params=base_params(point, ds, keys=("array", "bandwidth_hz", "duration_s")),
            argv=["DP3", "msin={ms}", "msin.datacolumn=DATA", "msout=.", "steps=[]", "numthreads={threads}"],
            container="astron",
            dataset=ds.name,
            parser="dp3",
        )
    ]
