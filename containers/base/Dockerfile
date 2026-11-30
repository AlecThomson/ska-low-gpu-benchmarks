# syntax=docker/dockerfile:1
# Shared stages for every image of one target. Build through docker-bake.hcl:
#   docker buildx bake base
#
#   build-base    compilers, -dev packages, build helpers (never published)
#   measures      casacore measures data, downloaded at build time
#   runtime-base  runtime libraries, python3 and the measures data
#   core-build    build-base + casacore (/opt/casacore) + EveryBeam (/opt/everybeam)
#   core          runtime-base + /opt/casacore + /opt/everybeam  (what images start from)
#   rust-build    core-build + Rust (/opt/rust, /opt/cargo)
#
# For the gpu target the build stages start from CUDA's devel image and the runtime
# stages from its much smaller runtime image (CUDA libraries, no toolkit); for
# the cpu target both are plain Ubuntu 24.04. Each project installs into its own
# /opt/<name> prefix, which the image stages copy from the build stages.

ARG BUILD_IMAGE
ARG RUNTIME_IMAGE

FROM ${BUILD_IMAGE} AS build-os
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# Everything any image needs to compile (containers/README.md, "Dependency audit").
FROM build-os AS build-base
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        bison \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        flex \
        gfortran \
        git \
        libboost-date-time-dev \
        libboost-dev \
        libboost-filesystem-dev \
        libboost-program-options-dev \
        libboost-python-dev \
        libboost-system-dev \
        libboost-test-dev \
        libboost-thread-dev \
        libcfitsio-dev \
        libclang-dev \
        libeigen3-dev \
        libfftw3-dev \
        libgsl-dev \
        libhdf5-dev \
        liblapack-dev \
        liblua5.3-dev \
        libopenblas-dev \
        libpng-dev \
        ninja-build \
        pkg-config \
        pybind11-dev \
        python3 \
        python3-dev \
        python3-numpy \
        python3-venv \
        wcslib-dev \
        wget \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*
# NumPy 2 for compiling casacore's Python converters (casa_python3), the same
# version the python image installs, so the two always match.
ARG NUMPY
RUN test -n "${NUMPY}" \
 && python3 -m venv /opt/build-venv \
 && /opt/build-venv/bin/pip install --no-cache-dir "numpy==${NUMPY}"
COPY --chmod=755 cmake-install.sh /usr/local/bin/cmake-install
COPY --chmod=755 register-libs.sh /usr/local/bin/register-libs
ENV CMAKE_PREFIX_PATH=/opt/casacore:/opt/everybeam:/opt/astron

# ASTRON only serves the latest snapshot, so record what was downloaded.
# Changing MEASURES_REFRESH forces a new download.
FROM build-base AS measures
ARG MEASURES_URL
ARG MEASURES_REFRESH
RUN test -n "${MEASURES_URL}" \
 && mkdir -p /opt/measures \
 && curl -fsSL --retry 5 --retry-all-errors -o /tmp/measures.ztar "${MEASURES_URL}" \
 && tar -xf /tmp/measures.ztar -C /opt/measures \
 && test -d /opt/measures/ephemerides \
 && test -d /opt/measures/geodetic \
 && { echo "url: ${MEASURES_URL}"; \
      echo "sha256: $(sha256sum /tmp/measures.ztar | cut -d' ' -f1)"; \
      echo "downloaded: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
      echo "refresh-key: ${MEASURES_REFRESH}"; } > /opt/measures/SOURCE \
 && rm /tmp/measures.ztar

# Runtime libraries for every image. Add new ones here rather than in an image
# so all images keep sharing this layer. The CI smoke test (containers/smoke.sh)
# fails if any binary or library in an image has an unresolved dependency.
FROM ${RUNTIME_IMAGE} AS runtime-base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ca-certificates \
        libboost-date-time1.83.0 \
        libboost-filesystem1.83.0 \
        libboost-program-options1.83.0 \
        libboost-python1.83.0 \
        libboost-system1.83.0 \
        libboost-thread1.83.0 \
        libcfitsio10t64 \
        libfftw3-double3 \
        libfftw3-single3 \
        libgfortran5 \
        libgomp1 \
        libgsl27 \
        libgslcblas0 \
        libhdf5-103-1t64 \
        libhdf5-cpp-103-1t64 \
        liblapack3 \
        liblua5.3-0 \
        libopenblas0-pthread \
        libpng16-16t64 \
        libpython3.12t64 \
        libwcs8 \
        python3 \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 register-libs.sh /usr/local/bin/register-libs
COPY --chmod=755 build-record.py /usr/local/bin/build-record
COPY --from=measures /opt/measures /opt/measures

FROM build-base AS core-build
# casacore: EveryBeam needs >= 3.6 and DP3 master >= 3.8.2; Ubuntu has 3.5.
# Compiled WITHOUT -march: EveryBeam, DP3 and WSClean compile and run small
# casacore-linked programs at configure time on the build machine, whose CPU
# may lack the target's instructions, and casacore is table I/O rather than a
# compute hot path. Sisco is off (needs libdeflate; unused here).
# casa_python3 (needed by python-casacore) is compiled against NumPy 2.
COPY --from=casacore-src / /src/casacore
RUN cmake -S /src/casacore -B /tmp/casacore -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/casacore \
        -DBUILD_PYTHON=OFF \
        -DBUILD_PYTHON3=ON \
        -DPython3_EXECUTABLE=/opt/build-venv/bin/python \
        -DBUILD_SISCO=OFF \
        -DBUILD_TESTING=OFF \
        -DUSE_OPENMP=ON \
        -DUSE_THREADS=ON \
        -DUSE_HDF5=ON \
        -DUSE_FFTW3=ON \
        -DUSE_READLINE=OFF \
        -DDATA_DIR=/opt/measures \
 && cmake --build /tmp/casacore \
 && cmake --install /tmp/casacore --strip \
 && rm -rf /tmp/casacore \
 && register-libs

# EveryBeam with the target's -march: consumers include its checkavx.h, which
# compares their flags with the library's, so they use the same -march.
# Its Python module goes to /opt/everybeam/python (the python image adds it to
# its venv). It downloads ska-sdp-func at configure time. Its public headers
# include aocommon, which it doesn't install, so copy its own submodule (the
# same commit) for hyperdrive's EveryBeam shim -- into a directory of its own,
# NOT include/: DP3 and WSClean bring newer aocommon versions, which an older
# copy on EveryBeam's public include path would shadow.
ARG MARCH
COPY --from=everybeam-src / /src/everybeam
# The gridded EEP model loaded a copy of its grid per station (see the patch).
COPY everybeam-eep-cache.patch /src/
RUN patch -p1 -d /src/everybeam < /src/everybeam-eep-cache.patch \
 && cmake-install /src/everybeam /opt/everybeam \
        -DBUILD_WITH_PYTHON=ON \
        -DPython3_EXECUTABLE=/usr/bin/python3 \
        -DPython3_LIBRARY_DIR=/opt/everybeam/python \
 && mkdir -p /opt/everybeam/aocommon/include \
 && cp -r /src/everybeam/external/aocommon/include/aocommon /opt/everybeam/aocommon/include/ \
 && test -f /opt/everybeam/include/EveryBeam/load.h \
 && register-libs

FROM runtime-base AS core
COPY --from=core-build /opt/casacore /opt/casacore
COPY --from=core-build /opt/everybeam /opt/everybeam
RUN register-libs
ENV PATH=/opt/everybeam/bin:/opt/casacore/bin:${PATH}
# Refs of the core stages, merged into each image's build record.
ARG CASACORE
ARG EVERYBEAM
RUN printf '{"refs": {"casacore": "%s", "everybeam": "%s"}}\n' "${CASACORE}" "${EVERYBEAM}" \
        > /opt/sksgpu-core.json

# Rust where every build finds it regardless of HOME.
FROM core-build AS rust-build
ARG RUST_TOOLCHAIN
ENV RUSTUP_HOME=/opt/rust \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:${PATH}
RUN test -n "${RUST_TOOLCHAIN}" \
 && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --no-modify-path \
 && rustc --version
