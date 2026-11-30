# Containers

Four images hold the tools. Each is built from source for one target CPU and,
for the `gpu` target, one GPU architecture.

| Image | Contents |
|---|---|
| `oskar` | OSKAR (master, `b91a569`) |
| `astron` | WSClean, DP3, IDG, and AOFlagger (which DP3 requires) |
| `hyperdrive` | hyperdrive fork (hyperbeam `ska-port`), linked against the image's EveryBeam |
| `python` | hyperbeam with `benches/ska_benchmark.py`, everybeam, python-casacore, ducc0; `gpu` images also have ska-sdp-func and cupy |

Every image also has casacore 3.8.2 and EveryBeam `ea7d377`. The
`hyperdrive-opt` image is the `hyperdrive` recipe built from the `ska-beam-perf`
branch, and is built only on request.

| Target | CPU flags | GPU | Base images |
|---|---|---|---|
| `cpu` | `-march=znver3` (AMD EPYC Milan / Zen 3) | none (no CUDA dependency) | `ubuntu:24.04` |
| `gpu` | `-march=sapphirerapids` | CUDA arch 90 (H100) | `nvidia/cuda:12.6.3` devel to build, runtime to publish |

The binaries use these instruction sets, so they won't run on older CPUs. For
other hardware, rebuild with `MARCH` and `CUDA_ARCH` set (see "Building
elsewhere"). Every C/C++ project gets `-march` explicitly, with `PORTABLE=ON`
so that none adds its own `-march=native`; Rust code gets `-C target-cpu`, and
ducc0 is built from source.

## Layout

The layout follows
[flint-containers](https://github.com/flint-crew/flint-containers): Docker
multi-stage builds, defined in `docker-bake.hcl` at the repository root.

```
containers/base/Dockerfile   stages shared by every image, built once per target:
  build-base     compilers and -dev packages (never published)
  runtime-base   runtime libraries, python3, casacore measures data
  core-build     build-base + casacore (/opt/casacore) + EveryBeam (/opt/everybeam)
  core           runtime-base + casacore + EveryBeam   <- every image starts here
  rust-build     core-build + Rust
containers/<image>/Dockerfile   builds its tools into /opt/<name> on core-build or
                                rust-build, then copies them onto core
```

- casacore and EveryBeam are compiled once per target and shared by all four
  images.
- The published images have no compilers or CUDA toolkit. `gpu` images carry
  only CUDA's runtime libraries; Apptainer's `--nv` provides the GPU driver
  from the host.
- Each upstream source is a named build context: a git URL at the commit or
  tag pinned in `docker-bake.hcl`. Changing one pin rebuilds only the stages
  that use it; a new DP3 commit, for example, rebuilds only DP3.
- Stages that don't depend on each other build in parallel: AOFlagger with
  IDG, and DP3 with WSClean.

## Builds on GitHub Actions

`.github/workflows/containers.yml` builds the images and pushes them to the
repository's registry on `ghcr.io`, in three stages:

1. **lint:** hadolint, shellcheck, actionlint, and a check that the bake file resolves.
2. **base:** the shared stages, one job per target.
3. **images:** one job per image and target (8 in parallel). Each builds its
   image, runs `containers/smoke.sh`, and pushes
   `ghcr.io/alecthomson/ska-low-gpu-benchmarks/<image>:<target>-<short sha>`
   and `<image>:<target>-latest`.

Every stage is stored in a registry build cache (`…/cache:<stage>-<target>`),
so a run rebuilds only the stages whose Dockerfile lines or pinned sources
changed. A run with no changes takes a few minutes.

Pull requests build and test the images without pushing them, using `main`'s
cache plus a cache of their own. The run on `main` after a merge also reads the
merged pull request's cache, so it only publishes.

Builds run on pull requests and pushes to `main` that change `containers/`,
`docker-bake.hcl` or the workflow, and by hand from Actions → Containers → Run
workflow, for chosen images and targets (this is how to build `hyperdrive-opt`).

`containers/smoke.sh` runs each image as Apptainer does: read-only, as a
non-root user, with no home directory. It checks that:

- the build record (`/opt/sksgpu-build.json`) is there;
- every ELF file under `/opt` finds all its shared libraries, except the GPU
  driver's;
- the tools start: `DP3`, `wsclean`, `aoflagger`, `oskar_sim_interferometer` and
  `hyperdrive` print their versions, `wsclean` reports IDG and EveryBeam, and
  the Python modules import.

A tool that needs the GPU driver, or a CPU instruction the runner lacks, is
reported as skipped; its libraries are still checked.

## Pulling the images

Run this on a node with internet access, such as a login node. It converts the
latest build of all 8 images into SIFs in `$SKSGPU_SIF`, named
`<image>-<target>.sif` as `config/tools.yaml` expects. The packages are public,
so no login is needed. (For a fork's private registry, set `SKSGPU_REGISTRY`
and run `apptainer registry login` first.)

```bash
containers/pull.sh
```

```bash
containers/pull.sh gpu astron              # one target, chosen images
```

```bash
TAG=<short sha> containers/pull.sh         # a specific build
```

Layers are cached in `$APPTAINER_CACHEDIR`, so later pulls download only the
layers that changed.

Each image records its target, compiler flags and source versions in
`/opt/sksgpu-build.json` and in its labels, and every benchmark result
includes that record:

```bash
apptainer exec $SKSGPU_SIF/astron-gpu.sif cat /opt/sksgpu-build.json
```

## Building elsewhere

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

Any version or setting can be overridden from the environment (`DP3=<commit>`,
`MARCH=x86-64-v4`, `CUDA_ARCH=80`, …). Convert the result to a SIF with
`apptainer build <file>.sif docker-daemon://<image>`.

## Dependency audit (2026-11-29)

Each recipe was checked against its sources at the pinned versions: the
packages its build looks for (`find_package`) and their minimum versions, its
C++ standard, its build options and their defaults, what it downloads during
configure, and its git submodules. These were compared with what
`containers/base/Dockerfile` installs on Ubuntu 24.04 (GCC 13, CMake 3.28,
Boost 1.83) and what the CUDA 12.6 images contain, using flint-containers'
compatibility rules (`tools/compat.toml`) as a guide.

| Project (pin) | Requirements and notes | Provided by |
|---|---|---|
| casacore v3.8.2 | C++20, and its headers need C++20 (`std::string::starts_with`, `string_view`'s iterator constructor). CMake 3.6, Boost 1.73, BISON 3, FLEX, CFITSIO 3.03, WCSLIB 4.20, FFTW3, LAPACK/BLAS, HDF5, GSL. Sisco (needs libdeflate) is off. `casa_python3` is built against NumPy 2.5.5. | build-base |
| EveryBeam `ea7d377` | C++20; casacore 3.6 or newer; Boost 1.73, CFITSIO, FFTW3f, GSL, LAPACK/BLAS, OpenMP, WCSLIB, HDF5 CXX, wget. Downloads ska-sdp-func during configure (needs Eigen3). The Python module installs to `/opt/everybeam/python`. `base/everybeam-eep-cache.patch` loads each gridded EEP file once: upstream loads the whole grid again for every station, GBs each for SKA-Low's grid. Jobs set `EVERYBEAM_DATADIR` to the image's data directory, since EveryBeam otherwise looks under the host's `CONDA_PREFIX`. | build-base, core-build |
| AOFlagger `654fa74` (master) | Required only by DP3. C++20; casacore, CFITSIO, HDF5 CXX, Boost, BLAS/LAPACK, Lua 5.3, PNG, Python and pybind11. Downloads aocommon and schaapcommon during configure. GUI off. No release yet has `2c22cfe` ("Add std:: before string"), which casacore 3.8 needs, hence a master commit. | build-base |
| IDG 1.3.0 | C++17, no casacore. Boost, LAPACK, OpenMP. The CUDA build needs the CUDA toolkit and downloads cudawrappers (nvrtc, cufft). Its executables link the driver library, so they're linked against the CUDA stubs. | build-base, CUDA devel |
| DP3 `b44a227` (master) | C++20; casacore 3.8.2 or newer; AOFlagger 3.1, EveryBeam, Boost 1.73, CFITSIO, GSL 2.2, LAPACK/BLAS, WCSLIB, HDF5 CXX; optionally IDG. The CUDA build needs CUDA, NVML and NVTX and downloads cudawrappers. Its CUDA solver hasn't compiled since commits `8bdb7cf8` and `76d69204` (April 2026) changed `SolverBase` for the CPU solvers only; `astron/dp3-cuda-solver.patch` makes the same changes to `IterativeDiagonalSolverCuda`, and lets `SolverFactory` create it for `datause=dual`, the only data it implements (upstream asks for `full`, so every GPU solve threw). Built with `BUILD_SHARED_LIBS=OFF` so that TrigDx is linked into `libDP3`. | build-base, CUDA devel |
| WSClean v3.8 | C++20; casacore 3.6 or newer (has `5a4dcde`, the casacore 3.8 fix). Boost 1.73, CFITSIO, GSL, LAPACK, WCSLIB, HDF5 CXX, pybind11. Downloads aocommon, schaapcommon and radler during configure. | build-base |
| OSKAR `b91a569` (master) | CMake 3.18. Finds casacore through `CASACORE_INC_DIR`/`CASACORE_LIB_DIR`. `oskar_ms` sets `-std=c++17`; the release flags override it with `-std=c++20` for casacore 3.8.2's headers. CUDA arch is given as `9.0`. There is no 2.13.1 tag. | build-base, CUDA devel |
| hyperdrive fork `0051b17` | Rust 1.88 or newer (1.100.1 used). The `everybeam` feature links `/opt/everybeam` and `/opt/casacore`. HDF5 is Ubuntu's shared library, not `hdf5-static`, whose bundled build has no zlib and can't read the gzip-compressed SKA-Low EEP grid. There's no `--cpu` flag without the `cuda` feature. Its C++20 shim includes aocommon, taken from EveryBeam's own submodule (`/opt/everybeam/aocommon/include`, kept off EveryBeam's include path so it can't shadow the newer aocommon of DP3 and WSClean), and `checkavx.h`, so it's compiled with the same `-march` as EveryBeam. | rust-build |
| python image | python-casacore 3.8.1 from its sdist, against `/opt/casacore`. ducc0 0.42.0 from its sdist (`portable-strip` plus explicit `-march`). hyperbeam `ska-port` built with maturin, against the shared HDF5. For `gpu`: ska-sdp-func `78f421b` (CUDA arch `9.0`) and cupy-cuda12x 14.2.0, with the CUDA headers (NVRTC, cudart and CCCL dev packages, `CUDA_PATH=/usr/local/cuda`) that cupy compiles its kernels against at run time. Wheels for numpy 2.5.5, h5py, casadata and pyyaml. | rust-build, pip |

**EveryBeam version.** Gridded EEP is correct from EveryBeam `ea7d377`
(2026-11-12, "GEC-695: Swap phi/theta in grid"). DP3 master is tested with
`3db2ce9`, two commits earlier; the two commits change only EEP-grid internals
and add a defaulted `Options::is_oskar`. DP3 v6.6's EveryBeam has no gridded
EEP, hence DP3 master. WSClean v3.8 uses none of the EveryBeam APIs that have
changed since its own pin.

**Programs run during configure.** EveryBeam, DP3 and WSClean compile and run
small casacore programs during configure, and DP3 also runs a BLAS check.
GitHub's runners may lack AVX-512, so casacore is compiled without `-march`
(it does table I/O, not heavy computation). EveryBeam's AVX check must see the
same flags as the library, because the projects that use it compare the two.
