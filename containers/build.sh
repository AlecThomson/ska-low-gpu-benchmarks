#!/usr/bin/env bash
# Build the benchmark containers (Apptainer SIF images).
#
#   containers/build.sh <target> [image ...]
#
#   target  cpu  CPU images, no CUDA, -march=znver3 (CPU nodes's AMD EPYC Milan)
#           gpu      GPU images, CUDA arch 90 (H100), -march=sapphirerapids
#           generic    portable images (MARCH=x86-64-v3, CUDA_ARCH="80;90" unless overridden)
#   image   oskar astron hyperdrive hyperdrive-opt python   (default: all but hyperdrive-opt)
#
# Normally the images are built by GitHub Actions (.github/workflows/containers.yml)
# and fetched with containers/pull.sh. This script is what that workflow runs,
# and the fallback for building on a login or interactive node; the
# compute nodes have no internet, and a build downloads the base image, apt
# packages, sources, Rust crates and pip packages. Run it in tmux; it builds
# one image at a time, at low priority. Images go to $SKSGPU_SIF (default
# $SKSGPU_DATA/sksgpu/sif) as <image>-<target>.sif, matching config/tools.yaml.
#
# Overrides: MARCH, CUDA_ARCH ("80;90"), GPU (none|cuda), JOBS,
# APPTAINER_BUILD_FLAGS (default --fakeroot; set it empty when building as
# root), and the *_REF variables below for source versions.
set -euo pipefail
trap 'echo "build.sh: line $LINENO: \"$BASH_COMMAND\" failed (exit $?)" >&2' ERR
echo "build.sh $*"

TARGET=${1:?"usage: $0 cpu|gpu|generic [image ...]"}
shift || true
IMAGES=${*:-"oskar astron hyperdrive python"}
HERE=$(cd "$(dirname "$0")" && pwd)
ENV_FILE=${SKSGPU_ENV_FILE:-$HERE/../.env}
if [[ -f "$ENV_FILE" ]]; then set -a; . "$ENV_FILE"; set +a; fi
SIF_DIR=${SKSGPU_SIF:-${SKSGPU_DATA:-$HOME}/sksgpu/sif}
mkdir -p "$SIF_DIR" "$SIF_DIR/build-logs"

# apptainer may need a module on the cluster.
if ! command -v apptainer >/dev/null && type module >/dev/null 2>&1; then
  module load "${SKSGPU_MODULES:-apptainer}"
fi
# Build scratch: node-local if there is one, else /tmp; the cache (base images) persists.
if [[ -z "${APPTAINER_TMPDIR:-}" ]]; then
  export APPTAINER_TMPDIR=${SKSGPU_LOCAL:-${TMPDIR:-/tmp}}/apptainer-tmp-$USER
fi
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-${SKSGPU_DATA:-$HOME}/sksgpu/apptainer-cache}
export SINGULARITY_TMPDIR=$APPTAINER_TMPDIR SINGULARITY_CACHEDIR=$APPTAINER_CACHEDIR
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

# The compute nodes have no internet access, so images are built elsewhere (a
# login or data-mover node) for each cluster's CPU and GPU explicitly. These
# are what -march=native / nvidia-smi report on the nodes (from the probe and
# build logs); override with MARCH / CUDA_ARCH, or MARCH=native to build for
# the machine you're on.
case "$TARGET" in
  cpu) GPU=${GPU:-none}; MARCH=${MARCH:-znver3}; CUDA_ARCH=${CUDA_ARCH:-none} ;;        # AMD EPYC Milan
  gpu) GPU=${GPU:-cuda}; MARCH=${MARCH:-sapphirerapids}; CUDA_ARCH=${CUDA_ARCH:-90} ;;      # Intel SPR + H100
  generic) GPU=${GPU:-cuda}; MARCH=${MARCH:-x86-64-v3}; CUDA_ARCH=${CUDA_ARCH:-"80;90"} ;;
  *) echo "unknown target $TARGET"; exit 1 ;;
esac

# What "native" resolves to on this node, for the record (compilation inside the
# build still targets this node's CPU).
MARCH_RESOLVED=$MARCH
if [[ "$MARCH" == native ]] && command -v gcc >/dev/null; then
  MARCH_RESOLVED=$( (gcc -march=native -Q --help=target 2>/dev/null || true) | awk '$1=="-march="{print $2; exit}')
  MARCH_RESOLVED=${MARCH_RESOLVED:-native}
fi

# Source versions (keep in sync with config/tools.yaml `versions`).
OSKAR_REF=${OSKAR_REF:-2.13.1}
EVERYBEAM_REF=${EVERYBEAM_REF:-ea7d3776e6abba4784062c946f8e324cdfd926a3}
IDG_REF=${IDG_REF:-1.3.0}
DP3_REF=${DP3_REF:-b44a22751c0b58d180debea120c9b0018947143e}
WSCLEAN_REF=${WSCLEAN_REF:-v3.8}
AOFLAGGER_REF=${AOFLAGGER_REF:-v3.4.0}
CASACORE_REF=${CASACORE_REF:-v3.8.2}
HYPERDRIVE_REPO=${HYPERDRIVE_REPO:-https://github.com/AlecThomson/mwa_hyperdrive}
HYPERDRIVE_REF=${HYPERDRIVE_REF:-0051b175e42b1fee8f31b3cbd997b55c52a78f85}
HYPERDRIVE_OPT_REF=${HYPERDRIVE_OPT_REF:-ska-beam-perf}
HYPERBEAM_REPO=${HYPERBEAM_REPO:-https://github.com/AlecThomson/mwa_hyperbeam}
HYPERBEAM_REF=${HYPERBEAM_REF:-11368b9cce2b6df92795d5e95695b846492561ff}
SDP_FUNC_REF=${SDP_FUNC_REF:-main}
DUCC0_VERSION=${DUCC0_VERSION:-0.42.0}

FLAGS=${APPTAINER_BUILD_FLAGS---fakeroot}   # unset -> --fakeroot; empty -> none (root)
# Parallel build jobs: all cores on a CI runner; a share of a shared node otherwise.
if [[ -n "${CI:-}" ]]; then JOBS=${JOBS:-$(nproc)}; else JOBS=${JOBS:-8}; fi
NICE=()
[[ -z "${CI:-}" ]] && NICE=(nice -n 10)
echo "target=$TARGET gpu=$GPU march=$MARCH ($MARCH_RESOLVED) cuda_arch=$CUDA_ARCH jobs=$JOBS -> $SIF_DIR"

# %files paths in the definitions are relative to the repository root.
cd "$HERE/.."

for img in $IMAGES; do
  def=$img
  ref_args=()
  case "$img" in
    hyperdrive-opt) def=hyperdrive; ref_args=(--build-arg "HYPERDRIVE_REF=$HYPERDRIVE_OPT_REF") ;;
    hyperdrive) ref_args=(--build-arg "HYPERDRIVE_REF=$HYPERDRIVE_REF") ;;
  esac
  out="$SIF_DIR/$img-$TARGET.sif"
  echo "=== building $out"
  # shellcheck disable=SC2086
  # Every image gets every version argument; each definition uses only its own.
  # The %test sections run the binaries, which may use instructions this build
  # machine lacks when MARCH targets another CPU, so they only run for native.
  test_flag=--notest
  [[ "$MARCH" == native ]] && test_flag=
  "${NICE[@]}" apptainer build $FLAGS --force --warn-unused-build-args $test_flag \
    --build-arg "IMAGE=$img-$TARGET" \
    --build-arg "JOBS=$JOBS" \
    --build-arg "GPU=$GPU" \
    --build-arg "MARCH=$MARCH" \
    --build-arg "MARCH_RESOLVED=$MARCH_RESOLVED" \
    --build-arg "CUDA_ARCH=$CUDA_ARCH" \
    --build-arg "OSKAR_REF=$OSKAR_REF" \
    --build-arg "EVERYBEAM_REF=$EVERYBEAM_REF" \
    --build-arg "IDG_REF=$IDG_REF" \
    --build-arg "DP3_REF=$DP3_REF" \
    --build-arg "WSCLEAN_REF=$WSCLEAN_REF" \
    --build-arg "AOFLAGGER_REF=$AOFLAGGER_REF" \
    --build-arg "CASACORE_REF=$CASACORE_REF" \
    --build-arg "HYPERDRIVE_REPO=$HYPERDRIVE_REPO" \
    --build-arg "HYPERBEAM_REPO=$HYPERBEAM_REPO" \
    --build-arg "HYPERBEAM_REF=$HYPERBEAM_REF" \
    --build-arg "SDP_FUNC_REF=$SDP_FUNC_REF" \
    --build-arg "DUCC0_VERSION=$DUCC0_VERSION" \
    "${ref_args[@]}" \
    "$out" "$HERE/$def.def"
  apptainer exec "$out" cat /opt/sksgpu-build.json || true
done
