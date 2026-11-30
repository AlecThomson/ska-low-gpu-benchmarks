# syntax=docker/dockerfile:1
# Python stack for the beam and gridding-kernel benchmarks, in /opt/venv:
#   hyperbeam (ska-port, python feature [+ cuda]) and its benches/ska_benchmark.py
#     in /opt/mwa_hyperbeam
#   everybeam (the core stages' EveryBeam ea7d377 Python module)
#   python-casacore built against the core stages' casacore (one casacore per process)
#   ducc0 built from source for the target's CPU
#   gpu target only: cupy and ska-sdp-func with its CUDA kernels (GPU w-stacking gridder)
# Build with: TARGET=gpu docker buildx bake python

FROM rust-build AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MARCH
ARG GPU
ARG CUDA_ARCH
ARG NUMPY
ARG H5PY
ARG CASADATA
ARG PYYAML
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# Wheels: the image is read-only under Apptainer, so bytecode is compiled at
# install time (pip's default).
# EveryBeam's module comes from /opt/everybeam through a .pth file, so it gets
# a minimal dist-info too: hyperbeam's ska_benchmark.py asks
# importlib.metadata for its version (0.9.2 at the pinned commit).
# The checks here only locate modules (find_spec), never import compiled code:
# it uses the target's -march, which the build machine may lack (SIGILL).
# containers/smoke.sh imports everything, and skips on such a machine.
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install \
        "numpy==${NUMPY}" "h5py==${H5PY}" "casadata==${CASADATA}" "pyyaml==${PYYAML}" \
 && site=$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])') \
 && echo /opt/everybeam/python > "${site}/everybeam.pth" \
 && /opt/venv/bin/python -c "import importlib.util as u; print('everybeam', u.find_spec('everybeam').origin)" \
 && ver=$(find /opt/everybeam -name '*ConfigVersion.cmake' -exec grep -h -o -m1 'PACKAGE_VERSION "[0-9.]*' {} + \
          | head -n 1 | grep -o '[0-9.]*$') \
 && test -n "${ver}" \
 && mkdir -p "${site}/everybeam-${ver}.dist-info" \
 && printf 'Metadata-Version: 2.1\nName: everybeam\nVersion: %s\n' "${ver}" \
        > "${site}/everybeam-${ver}.dist-info/METADATA" \
 && /opt/venv/bin/python -c "from importlib.metadata import version; print('everybeam metadata', version('everybeam'))"

# python-casacore against the core stages' casacore (which has casa_python3,
# compiled against the same NumPy), not the PyPI wheel with its own casacore.
ARG PYTHON_CASACORE
RUN /opt/venv/bin/pip install --no-binary python-casacore \
        --config-settings=cmake.define.CASACORE_ROOT_DIR=/opt/casacore \
        "python-casacore==${PYTHON_CASACORE}" \
 && /opt/venv/bin/python -c "import importlib.util as u; print('python-casacore', u.find_spec('casacore.tables').origin)"

# ducc0 from source with the target's instruction set. Its default
# ("native-strip") would tune for the build machine, so build it portable and
# pass -march explicitly.
ARG DUCC0
RUN DUCC0_OPTIMIZATION=portable-strip CFLAGS="-march=${MARCH}" CXXFLAGS="-march=${MARCH}" \
    /opt/venv/bin/pip install --no-binary ducc0 "ducc0==${DUCC0}"

# gpu target: cupy and ska-sdp-func with CUDA kernels (it takes the arch as "9.0").
ARG CUPY
COPY --from=sdp-func-src / /src/ska-sdp-func
RUN if [[ "${GPU}" == cuda ]]; then \
        /opt/venv/bin/pip install "cupy-cuda12x==${CUPY}" \
     && CMAKE_ARGS="-DFIND_CUDA=ON -DCUDA_ARCH=$(sed -E 's/([0-9])([0-9])/\1.\2/g' <<<"${CUDA_ARCH}")" \
        /opt/venv/bin/pip install /src/ska-sdp-func; \
    fi
# (Not imported here: without a GPU driver that's only a test of the build
# machine. containers/smoke.sh imports everything in the finished image.)

# hyperbeam with the SKA-Low models, linked to Ubuntu's shared HDF5 (the bundled
# static one has no zlib for gzip-compressed beam files). With an explicit --target, RUSTFLAGS
# apply to hyperbeam but not to build scripts (which run on the build machine).
COPY --from=hyperbeam-src / /src/mwa_hyperbeam
RUN features="python" \
 && if [[ "${GPU}" == cuda ]]; then \
        features="${features},cuda"; \
        export HYPERBEAM_CUDA_COMPUTE="${CUDA_ARCH%%;*}"; \
    fi \
 && RUSTFLAGS="-C target-cpu=${MARCH}" CARGO_TARGET_DIR=/tmp/target \
    MATURIN_PEP517_ARGS="--features ${features} --target x86_64-unknown-linux-gnu" \
    /opt/venv/bin/pip install /src/mwa_hyperbeam \
 && rm -rf /tmp/target \
 && /opt/venv/bin/pip show mwa_hyperbeam

FROM core AS python
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=build /opt/venv /opt/venv
# The checkout, for benches/ska_benchmark.py (sksgpu.tasks.beam)
COPY --from=hyperbeam-src / /opt/mwa_hyperbeam
RUN register-libs \
 && test -f /opt/mwa_hyperbeam/benches/ska_benchmark.py
ENV PATH=/opt/venv/bin:${PATH}
ARG TARGET
ARG GPU
# cupy compiles its kernels when they're first used (NVRTC), which needs the
# CUDA headers; CUDA's runtime image has none. As in the astron image, add the
# NVRTC, cudart and CCCL development packages for the image's CUDA version (the
# CUDA images set CUDA_VERSION), and tell cupy where they are.
ENV CUDA_PATH=/usr/local/cuda
RUN if [[ "${GPU}" == cuda ]]; then \
        test -n "${CUDA_VERSION:-}" \
     && v="$(cut -d. -f1-2 <<<"${CUDA_VERSION}" | tr . -)" \
     && apt-get update \
     && apt-get install -y --no-install-recommends \
            "cuda-nvrtc-dev-${v}" "cuda-cudart-dev-${v}" "cuda-cccl-${v}" \
     && apt-get clean \
     && rm -rf /var/lib/apt/lists/* \
     && ldconfig \
     && test -f /usr/local/cuda/include/cuda_runtime.h; \
    fi
ARG MARCH
ARG CUDA_ARCH
ARG NUMPY
ARG PYTHON_CASACORE
ARG DUCC0
ARG HYPERBEAM
ARG SDP_FUNC
ARG CUPY
ARG REVISION
RUN build-record python NUMPY PYTHON_CASACORE DUCC0 HYPERBEAM SDP_FUNC CUPY
