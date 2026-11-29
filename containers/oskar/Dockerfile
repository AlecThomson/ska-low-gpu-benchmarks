# syntax=docker/dockerfile:1
# OSKAR (simulation + DFT predict) in /opt/oskar, with CUDA for GPU nodes or
# CPU-only for CPU nodes, writing Measurement Sets through the core stages'
# casacore 3.8.2.
# Build with: CLUSTER=gpu docker buildx bake oskar

FROM core-build AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MARCH
ARG GPU
ARG CUDA_ARCH
COPY --from=oskar-src / /src/oskar
# OSKAR takes its CUDA architecture as e.g. "9.0" and sets the CMake
# architectures itself, so cmake-install runs as GPU=none here.
# casacore 3.8.2's headers need C++20 (std::string::starts_with, string_view's
# iterator constructor), but oskar_ms appends -std=c++17 to CMAKE_CXX_FLAGS;
# the release flags come after those on the compiler line, so -std=c++20 there
# wins.
RUN cuda=(-DFIND_CUDA=OFF); \
    if [[ "${GPU}" == cuda ]]; then \
        cuda=(-DFIND_CUDA=ON "-DCUDA_ARCH=$(sed -E 's/([0-9])([0-9])/\1.\2/g' <<<"${CUDA_ARCH}")"); \
    fi; \
    GPU=none cmake-install /src/oskar /opt/oskar \
        -DCASACORE_INC_DIR=/opt/casacore/include \
        -DCASACORE_LIB_DIR=/opt/casacore/lib \
        "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -std=c++20" \
        "${cuda[@]}" \
 && test -x /opt/oskar/bin/oskar_sim_interferometer

FROM core AS oskar
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=build /opt/oskar /opt/oskar
RUN register-libs
ENV PATH=/opt/oskar/bin:${PATH}
ARG CLUSTER
ARG GPU
ARG MARCH
ARG CUDA_ARCH
ARG OSKAR
ARG REVISION
RUN build-record oskar OSKAR
