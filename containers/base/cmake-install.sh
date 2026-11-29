#!/usr/bin/env bash
# Configure, build and install one CMake project for the target cluster.
#
#   cmake-install <source dir> <install prefix> [extra cmake args...]
#
# Uses the stage's MARCH, GPU and CUDA_ARCH build args (Dockerfile ARGs are in
# the environment of RUN). Every project gets -march=$MARCH explicitly, with
# PORTABLE=ON so none of them adds its own -march=native (which would tune for
# the build machine, not the cluster). Installed prefixes are found through
# CMAKE_PREFIX_PATH (set in build-base).
set -euo pipefail
src=${1:?usage: cmake-install <source> <prefix> [cmake args...]}
prefix=${2:?usage: cmake-install <source> <prefix> [cmake args...]}
shift 2
: "${MARCH:?MARCH must be set}"
if [[ "${MARCH}" == native ]]; then
    echo "MARCH=native would tune for the build machine; give the cluster's CPU" >&2
    exit 1
fi
cuda=()
if [[ "${GPU:-none}" == cuda ]]; then
    cuda=("-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:?CUDA_ARCH must be set for GPU builds}")
fi
build=$(mktemp -d)
set -x
cmake -S "${src}" -B "${build}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${prefix}" \
    "-DCMAKE_C_FLAGS=-march=${MARCH}" \
    "-DCMAKE_CXX_FLAGS=-march=${MARCH}" \
    -DPORTABLE=ON \
    -DBUILD_TESTING=OFF \
    "${cuda[@]}" \
    "$@"
cmake --build "${build}"
cmake --install "${build}" --strip
rm -rf "${build}"
