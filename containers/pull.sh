#!/usr/bin/env bash
# Fetch the container images built by GitHub Actions (.github/workflows/containers.yml)
# from ghcr.io into $SKSGPU_SIF. Run on a node with internet access (a login or
# interactive node), not a compute node.
#
#   containers/pull.sh                    # all images for both clusters (latest build)
#   containers/pull.sh gpu astron       # one target, chosen images
#   TAG=<git sha> containers/pull.sh      # a specific build (default: latest)
#
# The repository (and so its packages) is private, so log in once with a GitHub
# personal access token (classic) that has the `read:packages` scope:
#   module load apptainer
#   apptainer registry login --username <github user> oras://ghcr.io
set -euo pipefail
trap 'echo "pull.sh: line $LINENO: \"$BASH_COMMAND\" failed (exit $?)" >&2' ERR
HERE=$(cd "$(dirname "$0")" && pwd)
ENV_FILE=${SKSGPU_ENV_FILE:-$HERE/../.env}
if [[ -f "$ENV_FILE" ]]; then set -a; . "$ENV_FILE"; set +a; fi
if ! command -v apptainer >/dev/null && type module >/dev/null 2>&1; then
  module load "${SKSGPU_MODULES:-apptainer}"
fi
REGISTRY=${SKSGPU_REGISTRY:-oras://ghcr.io/alecthomson/ska-low-substation-gpu-tests}
SIF_DIR=${SKSGPU_SIF:-${SKSGPU_DATA:-$HOME}/sksgpu/sif}
TAG=${TAG:-latest}
TARGETS=${1:-"cpu gpu"}
shift || true
IMAGES=${*:-"oskar astron hyperdrive python"}
mkdir -p "$SIF_DIR"
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-${SKSGPU_DATA:-$HOME}/sksgpu/apptainer-cache}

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
