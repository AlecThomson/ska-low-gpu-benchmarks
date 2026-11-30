# syntax=docker/dockerfile:1
# WSClean, DP3 and IDG (+ AOFlagger, which DP3 requires), all in /opt/astron,
# on the shared core stages (casacore 3.8.2, EveryBeam ea7d377).
# GPU=cuda builds IDG's CUDA back end and DP3's CUDA solver; GPU=none a
# CPU-only image for the cpu target (no CUDA dependency).
# Build with: TARGET=gpu docker buildx bake astron

FROM core-build AS deps
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MARCH
ARG GPU
ARG CUDA_ARCH
RUN test -n "${MARCH}" && test -n "${GPU}"
# IDG's executables (always built) and DP3 link libraries that need the GPU
# driver's libcuda.so.1 and libnvidia-ml.so.1, which only exist at run time
# (Apptainer's --nv brings them from the host). The CUDA image has link-time
# stubs; expose them under the driver's names for the linker only. This stage
# is never published.
RUN if [[ "${GPU}" == cuda ]]; then \
        mkdir -p /usr/local/lib/cuda-stubs \
     && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/lib/cuda-stubs/libcuda.so.1 \
     && ln -s /usr/local/cuda/lib64/stubs/libnvidia-ml.so /usr/local/lib/cuda-stubs/libnvidia-ml.so.1; \
    fi
ENV LDFLAGS="-Wl,-rpath-link,/usr/local/lib/cuda-stubs"

# AOFlagger and IDG don't depend on each other, so they build at the same time;
# each stage is rebuilt only when its own source (or the core) changes.
FROM deps AS aoflagger
COPY --from=aoflagger-src / /src/aoflagger
RUN cmake-install /src/aoflagger /opt/astron -DENABLE_GUI=OFF

FROM deps AS idg
COPY --from=idg-src / /src/idg
RUN cuda=OFF; [[ "${GPU}" == cuda ]] && cuda=ON; \
    cmake-install /src/idg /opt/astron -DBUILD_LIB_CPU=ON -DBUILD_LIB_CUDA=${cuda}

# DP3 uses AOFlagger, EveryBeam and (for IDG prediction) IDG.
FROM deps AS dp3
COPY --from=aoflagger /opt/astron /opt/astron
COPY --from=idg /opt/astron /opt/astron
COPY --from=dp3-src / /src/dp3
# DP3 master's CUDA solver doesn't compile (see the patch's header).
# BUILD_SHARED_LIBS=OFF: DP3's CUDA build fetches cudawrappers, which turns it
# on, and TrigDx (fetched by DP3's predict submodule, library type unset) then
# becomes a shared library that nothing installs. Off, it is linked into
# libDP3 (declared SHARED itself) as in the CPU build.
COPY dp3-cuda-solver.patch /src/
RUN patch -p1 -d /src/dp3 < /src/dp3-cuda-solver.patch \
 && cuda=OFF && if [[ "${GPU}" == cuda ]]; then cuda=ON; fi \
 && cmake-install /src/dp3 /opt/astron "-DBUILD_WITH_CUDA=${cuda}" \
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON

# WSClean uses IDG and EveryBeam (not DP3), so it builds beside DP3.
FROM deps AS wsclean
COPY --from=idg /opt/astron /opt/astron
COPY --from=wsclean-src / /src/wsclean
RUN cmake-install /src/wsclean /opt/astron

FROM core AS astron
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=dp3 /opt/astron /opt/astron
COPY --from=wsclean /opt/astron /opt/astron
RUN register-libs
# WSClean refuses to run unless OpenBLAS is limited to one thread.
ENV PATH=/opt/astron/bin:${PATH} \
    OPENBLAS_NUM_THREADS=1 \
    OMP_PROC_BIND=true
ARG TARGET
ARG GPU
ARG MARCH
ARG CUDA_ARCH
ARG AOFLAGGER
ARG IDG
ARG DP3
ARG WSCLEAN
ARG REVISION
# IDG compiles its CUDA kernels when it runs, through cudawrappers' NVRTC
# wrapper, which dlopen()s "libnvrtc-builtins.so" (the unversioned name, from the
# -dev package) and passes NVRTC the toolkit's include directory for the
# kernels' headers. CUDA's runtime image has neither, so add the NVRTC, cudart
# and CCCL development packages matching the image's CUDA version (the CUDA
# images set CUDA_VERSION, e.g. 12.6.3 -> 12-6).
RUN if [[ "${GPU}" == cuda ]]; then \
        test -n "${CUDA_VERSION:-}" \
     && v="$(cut -d. -f1-2 <<<"${CUDA_VERSION}" | tr . -)" \
     && apt-get update \
     && apt-get install -y --no-install-recommends \
            "cuda-nvrtc-dev-${v}" "cuda-cudart-dev-${v}" "cuda-cccl-${v}" \
     && apt-get clean \
     && rm -rf /var/lib/apt/lists/* \
     && ldconfig \
     && ldconfig -p | grep -q 'libnvrtc-builtins.so ' \
     && test -f /usr/local/cuda/include/cuda_runtime.h; \
    fi
# The build record every benchmark row includes (sksgpu.runner).
RUN build-record astron AOFLAGGER IDG DP3 WSCLEAN
