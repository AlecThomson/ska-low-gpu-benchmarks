#!/usr/bin/env bash
# Build casacore and EveryBeam from source into /usr/local (run inside an image's %post).
# Shared by astron.def, python.def and hyperdrive.def, so all images use the
# same versions. See containers/README.md ("Dependency audit") for why each
# choice is made.
#
# Environment:
#   CASACORE_REF   casacore tag (e.g. v3.8.2)
#   EVERYBEAM_REF  EveryBeam commit (>= ea7d377: the gridded-EEP phi/theta fix)
#   MARCH          -march for EveryBeam (e.g. sapphirerapids)
#   JOBS           parallel build jobs
#   CUDA_ARGS      optional extra CMake args (e.g. -DCMAKE_CUDA_ARCHITECTURES=90)
#   PYTHON         optional: build casacore's casa_python3 and EveryBeam's Python
#                  bindings for this interpreter (needs NumPy installed in it)...
#   SITE_PACKAGES  ...installing the module here (e.g. the venv's site-packages)
set -euxo pipefail
: "${CASACORE_REF:?}" "${EVERYBEAM_REF:?}" "${MARCH:?}" "${JOBS:?}"

# casacore: EveryBeam needs >= 3.6 and Ubuntu 24.04 packages 3.5. Built WITHOUT
# -march, because EveryBeam/DP3/WSClean run small casacore-linked programs at
# configure time on the build machine (whose CPU may lack the target's
# instructions); casacore is table I/O, not the compute hot path. Sisco is off
# (it needs libdeflate, unused here). Measures data come from casacore-data.
# With PYTHON set, also build casacore's Python 3 converter library (casa_python3):
# python-casacore links every casacore component, including that one. It needs
# the interpreter's NumPy and Boost.Python.
CASA_PY=(-DBUILD_PYTHON=OFF -DBUILD_PYTHON3=OFF)
if [[ -n "${PYTHON:-}" ]]; then
  CASA_PY=(-DBUILD_PYTHON=OFF -DBUILD_PYTHON3=ON "-DPython3_EXECUTABLE=$PYTHON")
fi
git clone https://github.com/casacore/casacore.git /src/casacore
cd /src/casacore && git checkout "$CASACORE_REF"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DBUILD_TESTING=OFF "${CASA_PY[@]}" -DBUILD_SISCO=OFF \
    -DUSE_OPENMP=ON -DUSE_HDF5=ON -DUSE_FFTW3=ON -DUSE_THREADS=ON -DUSE_READLINE=OFF \
    -DDATA_DIR=/usr/share/casacore/data
cmake --build build -j"$JOBS" && cmake --install build
cd / && rm -rf /src/casacore
ldconfig

# EveryBeam, with the target's -march (its AVX check must see the same flags as
# the library; consumers compare the two via checkavx.h).
git clone --recursive https://git.astron.nl/RD/EveryBeam.git /src/everybeam
cd /src/everybeam && git checkout "$EVERYBEAM_REF" && git submodule update --init --recursive
PY_ARGS=(-DBUILD_WITH_PYTHON=OFF)
if [[ -n "${PYTHON:-}" ]]; then
  PY_ARGS=(-DBUILD_WITH_PYTHON=ON "-DPython3_EXECUTABLE=$PYTHON" "-DPython3_LIBRARY_DIR=${SITE_PACKAGES:?}")
fi
FLAGS="-O3 -march=$MARCH"
# shellcheck disable=SC2086
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
    "-DCMAKE_C_FLAGS=$FLAGS" "-DCMAKE_CXX_FLAGS=$FLAGS" -DPORTABLE=ON -DBUILD_TESTING=OFF \
    ${CUDA_ARGS:-} "${PY_ARGS[@]}"
cmake --build build -j"$JOBS" && cmake --install build
# EveryBeam's public headers include aocommon, which it doesn't install. Copy
# its own submodule (same commit) for consumers such as hyperdrive's shim.
cp -r external/aocommon/include/aocommon /usr/local/include/
cd / && rm -rf /src/everybeam
ldconfig
if [[ -n "${PYTHON:-}" ]]; then
  "$PYTHON" -c "import everybeam; print('everybeam python module:', everybeam.__file__)"
fi
