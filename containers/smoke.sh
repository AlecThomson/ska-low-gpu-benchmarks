#!/usr/bin/env bash
# Quick checks that an image works the way the benchmarks run it.
#
#   containers/smoke.sh <image name> <image ref>
#   e.g. containers/smoke.sh astron ghcr.io/alecthomson/ska-low-gpu-benchmarks/astron:gpu-dev
#
# Containers run as Apptainer runs them: read-only image, a non-root user and
# a HOME that doesn't exist. Checks:
#   1. the build record (/opt/sksgpu-build.json) is there;
#   2. every ELF file under /opt resolves all its shared libraries, except the
#      GPU driver's, which Apptainer's --nv brings from the host, and cupy's
#      optional backends (cuTENSOR, NCCL, cuDNN), which load only when used;
#   3. the tools start (versions, imports). A tool that needs the GPU driver to
#      load, or instructions this machine's CPU lacks (a gpu image on a
#      runner without AVX-512), is reported and skipped, not failed: check 2
#      already covers its libraries.
set -euo pipefail

name=${1:?usage: smoke.sh <name> <image>}
image=${2:?usage: smoke.sh <name> <image>}
driver_libs='lib(cuda|nvidia-ml|nvidia-[a-z0-9-]+)\.so'
# cupy's optional backends, loaded only when used (the benchmarks don't)
optional_libs='cupy_backends/.*lib(cutensor|cutensorMg|nccl|cudnn|cusparseLt)\.so'

# No entrypoint: apptainer exec doesn't run it (the CUDA images' prints a banner).
run() {
    docker run --rm --entrypoint= --read-only --tmpfs /tmp -w /tmp \
        --user 54321:54321 -e HOME=/nonexistent \
        "${image}" "$@"
}

echo "== ${name}: build record"
run cat /opt/sksgpu-build.json

echo "== ${name}: shared libraries"
unresolved=$(run python3 -c '
import os, subprocess
for root, dirs, files in os.walk("/opt"):
    if root == "/opt/measures":
        dirs[:] = []
        continue
    for name in files:
        path = os.path.join(root, name)
        if os.path.islink(path):
            continue
        try:
            with open(path, "rb") as f:
                if f.read(4) != b"\x7fELF":
                    continue
        except OSError:
            continue
        ldd = subprocess.run(["ldd", path], capture_output=True, text=True).stdout
        for line in ldd.splitlines():
            if "not found" in line:
                print(path + ": " + line.strip())
' | grep -v -E "${driver_libs}" | grep -v -E "${optional_libs}" || true)
if [[ -n "${unresolved}" ]]; then
    echo "FAIL: unresolved shared libraries:"
    echo "${unresolved}"
    exit 1
fi
echo "ok: every ELF file under /opt resolves its libraries (GPU driver libraries excepted)"

skipped=0
# check <description> <pattern> <command...>
# Passes if the output contains <pattern> (whatever the exit code: some tools
# exit non-zero after printing their version), or, with an empty pattern, if
# the command exits 0.
check() {
    local description=$1 pattern=$2 out rc
    shift 2
    rc=0
    out=$(run "$@" 2>&1) || rc=$?
    if [[ ${rc} == 132 ]]; then
        echo "skipped: ${description}: illegal instruction (this CPU can't run the target's -march)"
        skipped=$((skipped + 1))
    elif grep -q "error while loading shared libraries" <<<"${out}" && ! grep -q -E "${driver_libs}" <<<"${out}"; then
        echo "FAIL: ${description}: ${out}"
        exit 1
    elif grep -q "error while loading shared libraries" <<<"${out}"; then
        echo "skipped: ${description}: needs the GPU driver ($(grep -o -m1 -E "${driver_libs}[.0-9]*" <<<"${out}"))"
        skipped=$((skipped + 1))
    elif { [[ -n "${pattern}" ]] && grep -q -E -- "${pattern}" <<<"${out}"; } \
         || { [[ -z "${pattern}" ]] && [[ ${rc} == 0 ]]; }; then
        echo "ok: ${description}: $(grep -m1 -E -- "${pattern:-.}" <<<"${out}")"
    elif grep -q -E "${driver_libs}" <<<"${out}"; then
        echo "skipped: ${description}: needs the GPU driver ($(grep -o -m1 -E "${driver_libs}[.0-9]*" <<<"${out}"))"
        skipped=$((skipped + 1))
    else
        echo "FAIL: ${description} (exit ${rc}):"
        head -n 30 <<<"${out}"
        exit 1
    fi
}

echo "== ${name}: tools"
case "${name}" in
    astron)
        check "DP3" "DP3" DP3 --version
        check "wsclean" "WSClean version" wsclean --version
        check "wsclean has IDG" "IDG is available" wsclean --version
        check "wsclean has EveryBeam" "EveryBeam is available" wsclean --version
        # IDG's GPU kernels are compiled at run time by NVRTC, which loads this.
        if run test -d /usr/local/cuda; then
            check "NVRTC builtins (IDG on GPU)" "libnvrtc-builtins.so " sh -c 'ldconfig -p | grep libnvrtc-builtins'
            check "CUDA headers for NVRTC (IDG on GPU)" "cuda_runtime.h" ls /usr/local/cuda/include/cuda_runtime.h
        fi
        check "aoflagger" "AOFlagger" aoflagger --version
        ;;
    oskar)
        # prints just the version (e.g. "2.13.1-dev") and exits 1
        check "OSKAR" "^2\.[0-9]+\.[0-9]+" oskar_sim_interferometer --version
        ;;
    hyperdrive | hyperdrive-opt)
        check "hyperdrive" "hyperdrive" hyperdrive --version
        # The shared HDF5 (with deflate), not a bundled static one without zlib,
        # which can't read the gzip-compressed SKA-Low EEP grid.
        check "hyperdrive links the shared HDF5" "libhdf5" ldd /opt/hyperdrive/bin/hyperdrive
        ;;
    python)
        check "Python modules" "" python -c "import numpy, h5py, yaml, casadata, ducc0, everybeam, mwa_hyperbeam
import casacore.tables, casacore.measures
print('numpy', numpy.__version__, 'ducc0', ducc0.__version__)"
        if run test -d /opt/venv/lib/python3.12/site-packages/cupy; then
            # cupy creates its kernel cache ($HOME/.cupy) on import; on the
            # clusters HOME is mounted, here it isn't, so point it at /tmp.
            check "GPU modules" "" env CUPY_CACHE_DIR=/tmp/cupy \
                python -c "import cupy, ska_sdp_func.grid_data; print('cupy', cupy.__version__)"
            # cupy compiles kernels at run time and needs the CUDA headers for it.
            check "CUDA headers for cupy" "cuda_runtime.h" ls /usr/local/cuda/include/cuda_runtime.h
            check "cupy finds the CUDA headers" "/usr/local/cuda" env CUPY_CACHE_DIR=/tmp/cupy \
                python -c "from cupy import _environment as e; print(e.get_cuda_path())"
        fi
        check "ska_benchmark.py" "feko-dir" python /opt/mwa_hyperbeam/benches/ska_benchmark.py --help
        check "EveryBeam package metadata" "^0\." python -c "from importlib.metadata import version; print(version('everybeam'))"
        check "hyperbeam links the shared HDF5" "libhdf5" \
            sh -c 'find /opt/venv -name "mwa_hyperbeam*.so" -exec ldd {} +'
        ;;
    *)
        echo "unknown image ${name}"
        exit 1
        ;;
esac
echo "== ${name}: passed (${skipped} skipped)"
