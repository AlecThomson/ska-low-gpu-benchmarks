# Containers

There are four Apptainer images, each built from source with the target CPU's
instruction set and, for GPU images, the target GPU's CUDA architecture:

| Image | Contents | Optimisation |
|---|---|---|
| `oskar` | OSKAR | `-O3 -march`, CUDA arch |
| `astron` | WSClean, DP3, EveryBeam, IDG, AOFlagger | `-O3 -march` (`PORTABLE=ON` so the projects don't add their own), CUDA arch for IDG and DP3 |
| `hyperdrive` / `hyperdrive-opt` | hyperdrive fork (+ hyperbeam `ska-port`, vendored EveryBeam) | `RUSTFLAGS=-C target-cpu`, CUDA compute capability |
| `python` | hyperbeam wheel + `benches/ska_benchmark.py`, everybeam, python-casacore, ducc0, ska-sdp-func, cupy | ducc0 built from source with `native-strip`, hyperbeam with `target-cpu` |

## Build (GitHub Actions) and pull

The compute nodes have no internet access, so the images are built by GitHub
Actions (`.github/workflows/containers.yml`) and pushed to the repository's
container registry on `ghcr.io` as SIFs. There's one job per image and target,
8 in all. Each is compiled for its cluster explicitly:

| Target | CPU | GPU |
|---|---|---|
| `cpu` | `-march=znver3` (AMD EPYC Milan) | none |
| `gpu` | `-march=sapphirerapids` | CUDA arch 90 (H100) |

These are what the nodes themselves report, so this matches `-march=native` there.

**When builds run:**
- automatically when `containers/*.def` or `containers/build.sh` change on `main`;
- by hand from Actions → Containers → Run workflow, optionally for some images or targets only.

A full build is roughly 8–15 runner-hours, which counts against the private
repo's Actions minutes.

**Pull on the cluster.** Run this on a login or interactive node, since compute
nodes can't reach `ghcr.io`. Because the repo is private, log in once with a
GitHub personal access token (classic) that has the `read:packages` scope:

```bash
module load apptainer
```

```bash
apptainer registry login --username <github user> oras://ghcr.io
```

Then pull the latest build of all 8 images into `$SKSGPU_SIF`:

```bash
containers/pull.sh
```

```bash
containers/pull.sh gpu astron            # one target, chosen images
```

```bash
TAG=<short sha> containers/pull.sh         # a specific build
```

Images land in `$SKSGPU_SIF` (default `$SKSGPU_DATA/sksgpu/sif`). Each one records its
flags and source commits in `/opt/sksgpu-build.json`, and every benchmark row
includes that record:

```bash
apptainer exec $SKSGPU_DATA/sksgpu/sif/astron-gpu.sif cat /opt/sksgpu-build.json
```

## Build locally (fallback)

`containers/build.sh` is what the workflow runs. It also works on a login node
or an interactive node, because those have internet. It:
- loads the apptainer module;
- builds one image at a time with `--fakeroot`, at low priority, using 8 cores;
- writes the images to `$SKSGPU_SIF`.

Run it in `tmux`:

```bash
containers/build.sh gpu astron
```

```bash
containers/build.sh cpu
```

The optimised hyperbeam/hyperdrive (Phase 0b), once the `ska-beam-perf` branch
exists, can be built either through the workflow (images:
`hyperdrive-opt`) or locally:

```bash
containers/build.sh gpu hyperdrive-opt
```

### Building elsewhere

Build `generic` images on a machine where you have root, with an explicit
instruction set, then copy the SIFs to `$SKSGPU_SIF` and rename or symlink them
to the names in `config/tools.yaml`:

```bash
MARCH=x86-64-v4 CUDA_ARCH="80;90" APPTAINER_BUILD_FLAGS="" sudo -E containers/build.sh generic
```

Use `x86-64-v4` (AVX-512) only if both clusters support it, and `x86-64-v3`
(AVX2) otherwise. To check a node:

```bash
gcc -march=native -Q --help=target | grep -E 'march=|mavx512f '
```

Requires Apptainer ≥ 1.2, for `%arguments` / `--build-arg`. Versions are
pinned in `build.sh` and mirrored in `config/tools.yaml`.

## Dependency audit (2026-11-29)

Every definition was checked statically against its sources at the pinned
versions. For each project the audit listed the packages its build looks for
(`find_package`), its minimum versions, its build options and their defaults,
what it downloads during configure, and its git submodules. These were compared
with what each definition installs on Ubuntu 24.04 and with what the
`nvidia/cuda:12.6.3-devel-ubuntu24.04` base image already contains.

| Project (pin) | Requires (relevant options) | Provided by |
|---|---|---|
| casacore v3.8.2 | CMake 3.6, Boost 1.73, BISON 3, FLEX, CFITSIO 3.03, WCSLIB 4.20, FFTW3 (single, double, threads), LAPACK/BLAS, HDF5 (`USE_HDF5`), GSL (Dysco). Sisco needs LibDeflate 1.19, so it's turned off. Python bindings and readline are off. | apt (24.04: CMake 3.28, Boost 1.83, bison 3.8, wcslib 8.2, GSL 2.7) |
| AOFlagger v3.4.0 | casacore (casa, ms, tables, measures), Boost date_time/system (+ test lib), Lua 5.3, PNG, CFITSIO, WCSLIB, LAPACK/BLAS, HDF5, Python + pybind11 (submodule). GUI is off. | apt + our casacore |
| EveryBeam `ea7d377` (all images) | casacore 3.6 or newer, Boost 1.73, CFITSIO, FFTW3f, GSL, LAPACK/BLAS, OpenMP, WCSLIB, HDF5 CXX. Downloads and builds ska-sdp-func during configure, which needs Eigen3. | apt (+ `libeigen3-dev`) + our casacore |
| IDG 1.3.0 | Boost, LAPACK, OpenMP; CUDA build: CUDAToolkit and cudawrappers (downloaded). MKL, MPI, PMT and Python are all off by default. | apt + CUDA base image |
| DP3 `b44a227` (master) | CMake 3.15, AOFlagger 3.1 or newer, EveryBeam, Boost 1.73 filesystem/program_options, CFITSIO, GSL 2.2, LAPACK/BLAS, WCSLIB, HDF5 CXX, NumPy; CUDA build: CUDA, NVML, NVTX, cudawrappers (downloaded). | apt + CUDA base image (`cuda-nvml-dev`, `cuda-nvtx`) |
| WSClean v3.8 | CMake 3.23, casacore 3.6 or newer, Boost 1.73 filesystem/program_options, CFITSIO, GSL, LAPACK, WCSLIB, HDF5 CXX, pybind11 (CONFIG). Downloads aocommon, schaapcommon and radler during configure; radler needs casacore 3.6 or newer, GSL, WCSLIB and pybind11 (its docs and tests are off). | apt (`pybind11-dev`) + our casacore |
| hyperdrive fork `0051b17` | Rust; links the image's EveryBeam `ea7d377` and casacore 3.8.2 (feature `everybeam`, not the vendored 0.9.0) via `EVERYBEAM_DIR`/`CASACORE_DIR`. Its C++ shim uses 7 EveryBeam headers, unchanged since 0.9.0; they include aocommon (copied from EveryBeam's submodule) and `checkavx.h`, so the shim is compiled with the same `-march`. hdf5-src and fitsio-src need CMake and a C compiler; CUDA needs nvcc. | apt + rustup + `scripts/casacore_everybeam.sh` |
| python image | EveryBeam `ea7d377` with Python bindings in the venv; casacore 3.8.2 with `casa_python3` (needs NumPy and Boost.Python); python-casacore 3.8.1 from source against that casacore (scikit-build-core; Boost.Python3, BLAS/LAPACK, CFITSIO, WCSLIB, HDF5), so only one casacore is ever loaded. Also ducc0 from source, hyperbeam `ska-port` (maturin, Rust, clang, CMake), ska-sdp-func (CMake, Eigen3, CUDA), and wheels for casadata, h5py and cupy-cuda12x. | apt (+ `libboost-python-dev`) + pip + rustup + `scripts/casacore_everybeam.sh` |

**Version pairing.** Gridded EEP is correct only from EveryBeam `ea7d377`
(2026-11-12, "GEC-695: Swap phi/theta in grid", after GEC-694 added
conjugation and negation as in `skalow_feko`). So every image builds that
commit from source, using `scripts/casacore_everybeam.sh`. DP3 `master` is
tested with `3db2ce9`, 2 commits earlier. Those 2 commits change only the
EEP-grid internals and add a defaulted `Options::is_oskar`, with no build
changes; DP3, WSClean and hyperdrive's shim are unaffected. DP3 v6.6's
EveryBeam pin has no gridded EEP at all, which is why DP3 `master` is used.
WSClean v3.8 uses none of the EveryBeam APIs changed since its own pin.

**Programs run at configure time.** EveryBeam, DP3 and WSClean compile and
run small casacore-linked programs during configure, and DP3 also runs a BLAS
check. A GPU nodes image may be built on a runner without AVX-512, so casacore is
compiled without `-march`. Those programs are trivial and run anywhere.
EveryBeam's own AVX check must see the same flags as the library, because its
consumers compare the two.
