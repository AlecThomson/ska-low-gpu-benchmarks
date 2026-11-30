# syntax=docker/dockerfile:1
# hyperdrive (the fork with native SKA-Low beams via hyperbeam ska-port and an
# EveryBeam backend) in /opt/hyperdrive, linked against the core stages'
# EveryBeam ea7d377 and casacore 3.8.2 (feature `everybeam`, not the vendored
# 0.9.0). CUDA for the gpu target, CPU-only for cpu.
# Build with: TARGET=gpu docker buildx bake hyperdrive
# (the hyperdrive-opt target builds the same recipe at the Phase 0b branch)

FROM rust-build AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MARCH
ARG GPU
ARG CUDA_ARCH
COPY --from=hyperdrive-src / /src/hyperdrive
WORKDIR /src/hyperdrive
# - EveryBeam's telescope.h includes checkavx.h, so the C++ shim gets the same
#   -march as the library, and its headers include aocommon, from EveryBeam's
#   own submodule (EVERYBEAM_CXXFLAGS).
# - With an explicit --target, RUSTFLAGS apply to hyperdrive itself but not to
#   build scripts, which run on the build machine (whose CPU may differ).
# - HDF5 is Ubuntu's shared library (no hdf5-static): the bundled static build
#   has no zlib, so it can't read gzip-compressed beam files (the SKA-Low EEP
#   grid is), and EveryBeam in the same process already uses the shared one.
# - Bundled cfitsio keeps default flags: it runs small programs while it
#   builds and isn't a hot path.
# - hyperdrive and hyperbeam take a single compute capability, e.g. 90.
RUN test -n "${MARCH}" \
 && features="everybeam,cfitsio-static" \
 && if [[ "${GPU}" == cuda ]]; then \
        features="cuda,${features}"; \
        export HYPERDRIVE_CUDA_COMPUTE="${CUDA_ARCH%%;*}" HYPERBEAM_CUDA_COMPUTE="${CUDA_ARCH%%;*}"; \
    fi \
 && EVERYBEAM_DIR=/opt/everybeam CASACORE_DIR=/opt/casacore EVERYBEAM_CXXFLAGS="-march=${MARCH} -isystem /opt/everybeam/aocommon/include" \
    RUSTFLAGS="-C target-cpu=${MARCH}" CARGO_TARGET_DIR=/tmp/target \
    cargo install --locked --path . --features "${features}" --root /opt/hyperdrive \
        --target x86_64-unknown-linux-gnu \
 && rm -rf /tmp/target \
 && echo "${features}" > /opt/hyperdrive/FEATURES

FROM core AS hyperdrive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=build /opt/hyperdrive /opt/hyperdrive
ENV PATH=/opt/hyperdrive/bin:${PATH}
ARG TARGET
ARG GPU
ARG MARCH
ARG CUDA_ARCH
ARG HYPERDRIVE
ARG REVISION
RUN build-record hyperdrive HYPERDRIVE
