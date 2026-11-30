#!/usr/bin/env bash
# Fetch the container images built by GitHub Actions (.github/workflows/containers.yml)
# from ghcr.io and convert them to SIFs in $SKSGPU_SIF. Run on a node with
# internet access (a login or interactive node), not a compute node.
#
#   containers/pull.sh                    # all images for both targets (latest build)
#   containers/pull.sh gpu astron         # one target, chosen images
#   TAG=<short sha> containers/pull.sh    # a specific build (default: latest)
#
# Images are <image>-<target>.sif (cpu: CPU nodes, gpu: GPU nodes), matching
# config/tools.yaml. The packages are public; for a private fork's registry
# (SKSGPU_REGISTRY), log in once with a GitHub token that has `read:packages`:
#   apptainer registry login --username <github user> docker://ghcr.io
set -euo pipefail
trap 'echo "pull.sh: line $LINENO: \"$BASH_COMMAND\" failed (exit $?)" >&2' ERR
HERE=$(cd "$(dirname "$0")" && pwd)
# The same .env as sksgpu: $SKSGPU_ENV_FILE, else the $SKSGPU_SITE directory's,
# else the repository's.
if [[ -n "${SKSGPU_ENV_FILE:-}" ]]; then
  ENV_FILE=$SKSGPU_ENV_FILE
elif [[ -n "${SKSGPU_SITE:-}" && -d "${SKSGPU_SITE}" ]]; then
  ENV_FILE=$SKSGPU_SITE/.env
else
  ENV_FILE=$HERE/../.env
fi
# shellcheck disable=SC1090 # the user's settings
if [[ -f "$ENV_FILE" ]]; then set -a; . "$ENV_FILE"; set +a; fi
# A pull folder from the user's environment would be prepended to our
# (absolute) output paths.
unset APPTAINER_PULLFOLDER SINGULARITY_PULLFOLDER
if ! command -v apptainer >/dev/null && type module >/dev/null 2>&1; then
  module load "${SKSGPU_MODULES:-apptainer}"
fi
REGISTRY=${SKSGPU_REGISTRY:-docker://ghcr.io/alecthomson/ska-low-gpu-benchmarks}
SIF_DIR=${SKSGPU_SIF:-${SKSGPU_DATA:-$HOME}/sksgpu/sif}
TAG=${TAG:-latest}
TARGETS=${1:-"cpu gpu"}
shift || true
IMAGES=${*:-"oskar astron hyperdrive python"}
mkdir -p "$SIF_DIR"
echo "images -> $SIF_DIR (settings from ${ENV_FILE})"
# Layers are cached here, so pulling a new build only downloads what changed.
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-${SKSGPU_DATA:-$HOME}/sksgpu/apptainer-cache}
# Converting to SIF needs scratch space; the node-local disk if there is one.
if [[ -z "${APPTAINER_TMPDIR:-}" && -n "${SKSGPU_LOCAL:-}" ]]; then
  export APPTAINER_TMPDIR=$SKSGPU_LOCAL
fi

failed=()
for target in $TARGETS; do
  for img in $IMAGES; do
    ref="$REGISTRY/$img:$target-$TAG"
    out="$SIF_DIR/$img-$target.sif"
    echo "=== $ref -> $out"
    if apptainer pull --force "$out.partial" "$ref"; then
      mv "$out.partial" "$out"
      apptainer exec "$out" cat /opt/sksgpu-build.json 2>/dev/null || true
    else
      rm -f "$out.partial"
      failed+=("$img:$target-$TAG")
    fi
  done
done
if (( ${#failed[@]} )); then
  echo "could not pull: ${failed[*]}"
  echo "(not built yet? check the Actions tab; logged in? see the top of this script)"
  exit 1
fi
echo "images in $SIF_DIR"
