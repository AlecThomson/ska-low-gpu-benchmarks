# Containers

There are four images, each built from source for one target CPU and, for
the `gpu` target, one GPU architecture:

| Image | Contents |
|---|---|
| `oskar` | OSKAR (master, `b91a569`) |
| `astron` | WSClean, DP3, IDG, and AOFlagger (which DP3 requires) |
| `hyperdrive` | hyperdrive fork (hyperbeam `ska-port`, linked against the image's EveryBeam) |
| `python` | hyperbeam wheel + `benches/ska_benchmark.py`, everybeam, python-casacore, ducc0; the `gpu` images also get ska-sdp-func and cupy |

Every image also contains casacore 3.8.2 and EveryBeam `ea7d377`.
`hyperdrive-opt` is the `hyperdrive` recipe at the Phase 0b branch
(`ska-beam-perf`). It's built only on request.

| Target | CPU flags | GPU | Base images |
|---|---|---|---|
| `cpu` | `-march=znver3` (AMD EPYC Milan / Zen 3) | none, so no CUDA dependency | `ubuntu:24.04` |
| `gpu` | `-march=sapphirerapids` | CUDA arch 90 (H100) | `nvidia/cuda:12.6.3` devel (build), runtime (published) |

These are the reference CPU and GPU nodes the defaults are tuned for. The
binaries need those instruction sets: on other hardware, rebuild with `MARCH`
(and `CUDA_ARCH`) set (see "Build elsewhere"). Every C/C++ project is given `-march` explicitly, with
`PORTABLE=ON` so none adds its own `-march=native`. Rust code is built with
`-C target-cpu`, and ducc0 is built from source.

## Layout

The layout follows [flint-containers](https://github.com/flint-crew/flint-containers):
Docker multi-stage builds, driven by `docker-bake.hcl` at the repository root.

```
containers/base/Dockerfile   shared stages, built once per target:
  build-base     compilers and -dev packages (never published)
  runtime-base   runtime libraries, python3, casacore measures data
  core-build     build-base + casacore (/opt/casacore) + EveryBeam (/opt/everybeam)
  core           runtime-base + casacore + EveryBeam   <- every image starts here
  rust-build     core-build + Rust
containers/<image>/Dockerfile   builds its tools from core-build or rust-build into
                                /opt/<name>, then copies them onto core
```

- **Compiled once.** casacore and EveryBeam are compiled once per target and
  shared by all four images.
- **Small images.** The published images contain no compilers or CUDA toolkit.
  `gpu` images carry only CUDA's runtime libraries; the GPU driver comes from
  the host through `apptainer --nv`.
- **Sources as build contexts.** Each upstream source is a named build context
  (a git URL at a pinned commit or tag in `docker-bake.hcl`). Changing one ref
  rebuilds only the stages that use it. For example, a new DP3 commit rebuilds
  DP3 alone.
- **Parallel stages.** Independent stages build at the same time: AOFlagger
  with IDG, and DP3 with WSClean.

## Build (GitHub Actions) and pull

Compute nodes often have no internet access, so `.github/workflows/containers.yml`
builds the images and pushes them to the repository's registry on `ghcr.io`. It runs in three stages:

1. **lint:** hadolint, shellcheck, actionlint, and a check that the bake file resolves.
2. **base:** builds the shared stages, one job per target.
3. **images:** one job per image and target, 8 in parallel. Each builds its
   image, runs `containers/smoke.sh`, then pushes
   `ghcr.io/alecthomson/ska-low-gpu-benchmarks/<image>:<target>-<short sha>`
   and `:<target>-latest`.

**Caching.** Every stage's result goes into a registry build cache
(`…/cache:<stage>-<target>`). A run therefore rebuilds only the stages whose
Dockerfile lines or source refs changed. A run with no changes takes minutes;
a run that changes only `DP3` recompiles DP3 alone. Pull requests build and
test from main's cache, plus their own cache scope, and push no images. The run
on `main` after a merge also reads the merged pull request's cache, so it
rebuilds nothing the pull request already built and just publishes.

**When builds run:**
- on pull requests and pushes to `main` that touch `containers/`,
  `docker-bake.hcl` or the workflow;
- by hand from Actions → Containers → Run workflow, for chosen images and
  targets. Use this for `hyperdrive-opt`.

**Smoke test** (`containers/smoke.sh`). This runs each image the way Apptainer
does: read-only, as a non-root user, with no HOME. It checks three things:
- the build record is present;
- every ELF file under `/opt` resolves all its shared libraries, apart from the
  GPU driver's;
- the tools start: `DP3`, `wsclean`, `aoflagger`, `oskar_sim_interferometer` and
  `hyperdrive` print their versions, `wsclean` reports IDG and EveryBeam, and the
  Python modules import.

A tool that needs the GPU driver, or the target's `-march` on a runner whose CPU
lacks it, is reported as skipped, and its libraries are still checked.

**Pull on the cluster.** Run this on a node with internet access (a login
node). The packages are public, so no login is needed (for a private fork's
registry, set `SKSGPU_REGISTRY` and `apptainer registry login` first). It
converts the latest build of all 8 images into SIFs in `$SKSGPU_SIF`, named
`<image>-<target>.sif` as `config/tools.yaml` expects.
Layers are cached in `$APPTAINER_CACHEDIR`, so later pulls download only the
layers that changed:

```bash
containers/pull.sh
```

```bash
containers/pull.sh gpu astron              # one target, chosen images
```

```bash
TAG=<short sha> containers/pull.sh         # a specific build
```

Each image records its target, flags and source refs in
`/opt/sksgpu-build.json`, and every benchmark row includes that record. The
same details are in the image labels:

```bash
apptainer exec $SKSGPU_SIF/astron-gpu.sif cat /opt/sksgpu-build.json
```

## Build elsewhere

On any machine with Docker and Buildx:

```bash
docker buildx bake --print                       # what would be built, with every version
```

```bash
TARGET=cpu docker buildx bake                    # all images for the cpu target
```

```bash
TARGET=gpu docker buildx bake astron --set astron.output=type=docker
```

```bash
containers/smoke.sh astron ghcr.io/alecthomson/ska-low-gpu-benchmarks/astron:gpu-dev
```

Override any version or setting from the environment (`DP3=<commit>`,
`MARCH=x86-64-v4`, `CUDA_ARCH=80`, …). Then convert the image with
`apptainer build <file>.sif docker-daemon://<image>`.

## Dependency audit (2026-11-29)

Every recipe was checked statically against its sources at the pinned
versions. For each project the audit listed:
- the packages its build looks for (`find_package`) and their minimum versions;
- its C++ standard;
- its build options and their defaults;
- what it downloads during configure;
- its git submodules.

These were compared with what `containers/base/Dockerfile` installs on Ubuntu
24.04 (GCC 13, CMake 3.28, Boost 1.83) and with what the CUDA 12.6 images
contain. The checks follow the compatibility rules in
flint-containers' `tools/compat.toml`.

| Project (pin) | Requires (relevant options) | Provided by |
|---|---|---|
| casacore v3.8.2 | Compiles as C++20, and **its headers need C++20** (`std::string::starts_with`, `string_view`'s iterator constructor). Every consumer compiles as C++20 except OSKAR's `oskar_ms` (`-std=c++17`), which gets `-std=c++20` through the release flags. A first audit only searched the headers for C++20 syntax and missed the library calls; the CI build caught it. Needs CMake 3.6, Boost 1.73, BISON 3, FLEX, CFITSIO 3.03, WCSLIB 4.20, FFTW3, LAPACK/BLAS, HDF5, GSL. Sisco (needs libdeflate) is off. `casa_python3` is built against NumPy 2.5.5. | build-base |
| EveryBeam `ea7d377` | C++20; casacore 3.6 or newer; Boost 1.73, CFITSIO, FFTW3f, GSL, LAPACK/BLAS, OpenMP, WCSLIB, HDF5 CXX, wget. Downloads ska-sdp-func during configure, which needs Eigen3. The Python module (pybind11 submodule) installs to `/opt/everybeam/python`. | build-base + core-build |
| AOFlagger `654fa74` (master) | Only DP3 requires it (`find_package(AOFlagger 3.1 REQUIRED)`). C++20; casacore, CFITSIO, HDF5 CXX, Boost, BLAS/LAPACK, Lua 5.3, PNG, Python + pybind11 (CONFIG). Downloads aocommon and schaapcommon during configure. GUI is off. **No release has `2c22cfe`** ("Add std:: before string"), which is needed because casacore 3.8 dropped `using std::string`, so a master commit is used. | build-base (`pybind11-dev`, `liblua5.3-dev`) |
| IDG 1.3.0 | C++17, no casacore. Boost, LAPACK, OpenMP. The CUDA build needs CUDAToolkit and downloads cudawrappers (which needs nvrtc and cufft). | build-base + CUDA devel |
| DP3 `b44a227` (master) | C++20; **casacore 3.8.2 or newer**; AOFlagger 3.1, EveryBeam, Boost 1.73 filesystem/program_options, CFITSIO, GSL 2.2, LAPACK/BLAS, WCSLIB, HDF5 CXX; optionally IDG and NumPy. The CUDA build needs CUDA, NVML and NVTX, and downloads cudawrappers. Needs its aocommon, pybind11, schaapcommon and predict submodules. **Its CUDA solver has not compiled since April 2026**: `8bdb7cf8` and `76d69204` changed `SolverBase` (`Solve`, `ApplyConstraints`, `MakeResult`, `NSubSolutions`) and updated only the CPU solvers. `containers/astron/dp3-cuda-solver.patch` ports `IterativeDiagonalSolverCuda` the same way. That is DP3's only CUDA solver, and it does diagonal solves only, so DP3's GPU runs use `calibration.dp3_gpu_mode: diagonal`. | build-base + CUDA devel |
| WSClean v3.8 | C++20; casacore 3.6 or newer, and it has `5a4dcde` (the casacore-3.8 string fix). Boost 1.73, CFITSIO, GSL, LAPACK, WCSLIB, HDF5 CXX, pybind11 (CONFIG). Downloads aocommon, schaapcommon and radler during configure. | build-base |
| OSKAR `b91a569` (master) | CMake 3.18. Takes casacore through `CASACORE_INC_DIR`/`CASACORE_LIB_DIR`. `oskar_ms` forces `-std=c++17`, which is overridden to C++20 for casacore 3.8.2's headers. `oskar_ms` uses only `casacore::String`, with no unqualified `std` names. CUDA arch is given as `9.0`. There is no `2.13.1` tag, so the old pin had been silently falling back to master. | build-base + CUDA devel |
| hyperdrive fork `0051b17` | Rust 1.88 or newer (1.100.1 is used). Feature `everybeam` links `/opt/everybeam` and `/opt/casacore`, which are its build script's defaults. Its C++20 shim includes aocommon (EveryBeam's own submodule, copied to `/opt/everybeam/aocommon/include`: off EveryBeam's public include path, where it would shadow the newer aocommon of DP3 and WSClean) and `checkavx.h`, so it's compiled with the same `-march`. Builds without `.git`, since its `built` crate tolerates that. `hdf5-static` and `cfitsio-static` need CMake and a C compiler; CUDA needs nvcc. | rust-build |
| python image | python-casacore 3.8.1, built from the PyPI sdist against `/opt/casacore` (scikit-build-core, C++20, Boost.Python). ducc0 0.42.0 from its sdist: `portable-strip` plus explicit `-march`, and it needs CMake 3.30, which pip fetches. hyperbeam `ska-port` built with maturin (Rust 1.88 or newer). For the `gpu` target, ska-sdp-func `78f421b` (CMake, Eigen3, CUDA arch `9.0`) and the cupy-cuda12x 14.2.0 wheel. Wheels for numpy 2.5.5, h5py, casadata and pyyaml (all have cp312 wheels). | rust-build + pip |

**Why EveryBeam `ea7d377`.** Gridded EEP is correct only from EveryBeam
`ea7d377` (2026-11-12, "GEC-695: Swap phi/theta in grid", after GEC-694 added
conjugation and negation as in `skalow_feko`). DP3 `master` is tested with
`3db2ce9`, 2 commits earlier. Those 2 commits change only the EEP-grid
internals and add a defaulted `Options::is_oskar`, with no build changes. DP3
v6.6's EveryBeam pin has no gridded EEP at all, which is why DP3 `master` is
used. WSClean v3.8 uses none of the EveryBeam APIs changed since its own pin.

**Programs run at configure time.** EveryBeam, DP3 and WSClean compile and run
small casacore-linked programs during configure, and DP3 also runs a BLAS
check. GitHub's runners may lack AVX-512, so casacore is compiled without
`-march`; it is table I/O, not a hot path. The test programs themselves are
trivial. EveryBeam's own AVX check must see the same flags as the library,
because its consumers compare the two.

**Runtime libraries.** The published images hold only runtime packages
(`runtime-base`). The smoke test fails if any library is missing, so a gap
there shows up in CI rather than on the cluster.
