"""In-memory w-gridding kernels: ``python -m sksgpu.kernels --ms X --impl ducc0|ska-sdp-func``.

Loads UVW, frequencies and Stokes I visibilities into memory (untimed), then
times gridding (vis -> dirty) and degridding (dirty -> vis) with the same
w-stacking algorithm on CPU (ducc0.wgridder) or GPU (ska-sdp-func
GridderUvwEsFft). Host<->device copies are timed separately. Prints one
JSON line of timings (median of --repeats, after one warm-up call).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import numpy as np


def load_ms(path: str, max_rows: int | None = None):
    from casacore.tables import table

    with table(path, ack=False) as t:
        n = t.nrows() if max_rows is None else min(max_rows, t.nrows())
        uvw = t.getcol("UVW", 0, n).astype(np.float64)
        data = t.getcol("DATA", 0, n)
        flag = t.getcol("FLAG", 0, n)
    with table(f"{path}/SPECTRAL_WINDOW", ack=False) as spw:
        freq = spw.getcell("CHAN_FREQ", 0).astype(np.float64)
    vis = 0.5 * (data[..., 0] + data[..., 3])  # Stokes I (linear feeds)
    wgt = (~(flag[..., 0] | flag[..., 3])).astype(np.float32)
    return uvw, freq, vis.astype(np.complex64), wgt


def _timed(fn, repeats: int):
    t = time.perf_counter()
    fn()
    first = time.perf_counter() - t
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return first, statistics.median(times)


def run_ducc0(uvw, freq, vis, wgt, npix, pix_rad, eps, threads, repeats) -> dict:
    from ducc0.wgridder import dirty2ms, ms2dirty

    out = {}
    dirty = {}

    def grid():
        dirty["d"] = ms2dirty(
            uvw=uvw,
            freq=freq,
            ms=vis,
            wgt=wgt,
            npix_x=npix,
            npix_y=npix,
            pixsize_x=pix_rad,
            pixsize_y=pix_rad,
            nu=0,
            nv=0,
            epsilon=eps,
            do_wstacking=True,
            nthreads=threads,
        )

    def degrid():
        dirty2ms(
            uvw=uvw,
            freq=freq,
            dirty=dirty["d"].astype(np.float32),
            wgt=wgt,
            pixsize_x=pix_rad,
            pixsize_y=pix_rad,
            nu=0,
            nv=0,
            epsilon=eps,
            do_wstacking=True,
            nthreads=threads,
        )

    out["grid_first_s"], out["grid_s"] = _timed(grid, repeats)
    out["degrid_first_s"], out["degrid_s"] = _timed(degrid, repeats)
    return out


def run_sdp_func(uvw, freq, vis, wgt, npix, pix_rad, eps, threads, repeats) -> dict:
    import cupy as cp
    from ska_sdp_func.grid_data import GridderUvwEsFft

    out = {}
    # ska-sdp-func needs every buffer in one precision, the visibilities' (here
    # single: complex64 visibilities, float32 weights and image, so float32 uvw).
    real = np.float32 if np.asarray(vis).dtype == np.complex64 else np.float64
    uvw, freq, wgt = (np.asarray(a, dtype=real) for a in (uvw, freq, wgt))
    t = time.perf_counter()
    d_uvw = cp.asarray(uvw)
    d_freq = cp.asarray(freq)
    d_vis = cp.asarray(vis)
    d_wgt = cp.asarray(wgt)
    d_dirty = cp.zeros((npix, npix), dtype=real)
    cp.cuda.runtime.deviceSynchronize()
    out["h2d_s"] = time.perf_counter() - t
    # ska-sdp-func finds the w range itself (GridderUvwEsFft at the pinned commit).
    gridder = GridderUvwEsFft(d_uvw, d_freq, d_vis, d_wgt, d_dirty, pix_rad, pix_rad, eps, True)

    def grid():
        d_dirty.fill(0)
        gridder.grid_uvw_es_fft(d_uvw, d_freq, d_vis, d_wgt, d_dirty)
        cp.cuda.runtime.deviceSynchronize()

    def degrid():
        gridder.ifft_grid_uvw_es(d_uvw, d_freq, d_vis, d_wgt, d_dirty)
        cp.cuda.runtime.deviceSynchronize()

    out["grid_first_s"], out["grid_s"] = _timed(grid, repeats)
    out["degrid_first_s"], out["degrid_s"] = _timed(degrid, repeats)
    t = time.perf_counter()
    cp.asnumpy(d_dirty)
    out["d2h_s"] = time.perf_counter() - t
    return out


IMPLS = {"ducc0": run_ducc0, "ska-sdp-func": run_sdp_func}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ms", required=True)
    p.add_argument("--impl", choices=sorted(IMPLS), required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--scale-arcsec", type=float, required=True)
    p.add_argument("--epsilon", type=float, default=1e-4)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-rows", type=int, default=None)
    a = p.parse_args(argv)
    t = time.perf_counter()
    uvw, freq, vis, wgt = load_ms(a.ms, a.max_rows)
    res = {"impl": a.impl, "load_s": time.perf_counter() - t, "n_vis": int(vis.size)}
    try:
        res.update(
            IMPLS[a.impl](
                uvw,
                freq,
                vis,
                wgt,
                a.size,
                np.deg2rad(a.scale_arcsec / 3600),
                a.epsilon,
                a.threads,
                a.repeats,
            )
        )
        res["ok"] = 1
    except Exception as exc:  # noqa: BLE001 - reported in the JSON and exit status
        res["ok"] = 0
        print(f"kernel benchmark failed: {exc!r}", file=sys.stderr)
    print(json.dumps(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
