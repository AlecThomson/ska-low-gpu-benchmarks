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
