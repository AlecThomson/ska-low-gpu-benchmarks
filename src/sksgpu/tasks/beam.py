"""Task 3: SKA-Low beam evaluation, hyperbeam (CPU / GPU) vs EveryBeam.

Runs hyperbeam's own ``benches/ska_benchmark.py``, which times all three
models (analytic, EEP grid, FEKO spherical wave) against EveryBeam with
identical inputs and cross-checks the outputs. The JSON it writes is attached
to the run record and expanded into per-(tool, device, model) rows by the
analysis. The script lives in the python container at
``/opt/mwa_hyperbeam/benches/ska_benchmark.py`` (see containers/python/Dockerfile).
"""

from __future__ import annotations

from . import RunSpec

TASK = "beam"
SCRIPT = "/opt/mwa_hyperbeam/benches/ska_benchmark.py"


def specs(cfg, point: dict, ds, device_list: list[str]) -> list[RunSpec]:
    """One run per device: the CPU run (on a CPU node) contributes the CPU and
    EveryBeam numbers, the GPU run (on a GPU node) the GPU numbers."""
    n_dir = int(point.get("n_dir", 10000))
    freq = float(cfg.observation["frequency"]["start_hz"]) + float(point["bandwidth_hz"]) / 2
    out = []
    for dev in device_list:
        argv = [
            "python",
            SCRIPT,
            "--feko-dir",
            "{feko_dir}",
            "--grid-file",
            "{eep_grid_file}",
            "--freq",
            f"{freq:.1f}",
            "--n-dirs",
            str(n_dir),
            "--n-sph-dirs",
            str(max(1, n_dir // 5)),
            "--n-station-dirs",
            str(max(1, n_dir // 5)),
            "--repeats",
            str(int(point.get("beam_repeats", 5))),
            "--grid-size",
            str(int(point.get("beam_grid_size", 64))),
            "--json",
            "{out}/beam.json",
        ]
        if dev == "cpu":
            argv.append("--no-gpu")
        else:
            argv.append("--skip-batched")  # the batched CPU comparison belongs to the CPU run
        out.append(
            RunSpec(
                task=TASK,
                tool="ska_benchmark",
                device=dev,
                params={
                    "n_dir": n_dir,
                    "freq_hz": freq,
                    "n_station_elements": 256,
                    "repeats": int(point.get("beam_repeats", 5)),
                },
                argv=argv,
                container="python",
                dataset=None,
                parser="none",
                use_gpu=dev == "gpu",
                validate={"kind": "exists", "paths": ["{out}/beam.json"]},
                json_output="{out}/beam.json",
            )
        )
    return out
