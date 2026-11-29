# Versions and build targets for the benchmark images (layout follows
# https://github.com/flint-crew/flint-containers).
#
#   docker buildx bake --print                  show what would be built
#   TARGET=cpu docker buildx bake               all images for the CPU nodes
#   TARGET=gpu docker buildx bake astron        one image for the GPU nodes
#
# Each image is built once per target, for one CPU (and GPU) explicitly:
#   cpu  -march=znver3 (AMD EPYC Milan / Zen 3), no CUDA, Ubuntu 24.04 base
#   gpu  -march=sapphirerapids, CUDA arch 90 (H100), CUDA 12.6 base
# and published as ghcr.io/<owner>/<repo>/<image>:<target>-<tag>. The binaries
# need those instruction sets: for other CPUs, rebuild with MARCH (and
# CUDA_ARCH) set, e.g. MARCH=x86-64-v3 for any AVX2 machine.
#
# Shared stages (containers/base/Dockerfile) hold everything the images have in
# common, casacore and EveryBeam included, so they are compiled once per
# target. Upstream sources are named build contexts (git URLs), so a changed
# ref rebuilds exactly the stages that use it, and the registry build cache
# (CACHE_REF) lets CI skip every stage whose inputs haven't changed.
#
# Any variable can be overridden from the environment.
# https://docs.docker.com/build/bake/

# --- Versions -----------------------------------------------------------------
# Checked against each other statically (containers/README.md, "Dependency
# audit"). Keep config/tools.yaml `versions` in sync.

# https://hub.docker.com/_/ubuntu
variable "UBUNTU_IMAGE" {
  default = "ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b"
}
# https://hub.docker.com/r/nvidia/cuda (devel for building, runtime for the published images)
variable "CUDA_DEVEL_IMAGE" { default = "nvidia/cuda:12.6.3-devel-ubuntu24.04" }
variable "CUDA_RUNTIME_IMAGE" { default = "nvidia/cuda:12.6.3-runtime-ubuntu24.04" }

# https://github.com/casacore/casacore (DP3 master needs >= 3.8.2)
variable "CASACORE" { default = "v3.8.2" }

# https://git.astron.nl/RD/EveryBeam (>= ea7d377: gridded-EEP phi/theta fix, GEC-695)
variable "EVERYBEAM" { default = "ea7d3776e6abba4784062c946f8e324cdfd926a3" }

# https://gitlab.com/aroffringa/aoflagger (only because DP3 requires it). No
# release has 2c22cfe ("Add std:: before string"), needed with casacore >= 3.8.
variable "AOFLAGGER" { default = "654fa7476fe1fa502e84473bb4d9f3b2c67e7c78" }

# https://git.astron.nl/RD/idg
variable "IDG" { default = "1.3.0" }

# https://git.astron.nl/RD/DP3 (master: v6.6 predates gridded EEP in EveryBeam)
variable "DP3" { default = "b44a22751c0b58d180debea120c9b0018947143e" }

# https://gitlab.com/aroffringa/wsclean (v3.8 has 5a4dcde, needed with casacore >= 3.8)
variable "WSCLEAN" { default = "v3.8" }

# https://github.com/OxfordSKA/OSKAR (master, 2.13.1-dev: element-response
# conjugate/negate options; there is no 2.13.1 tag)
variable "OSKAR" { default = "b91a5698c4541c4d420f8b7fb9c27b456ae5d8e6" }

# hyperdrive fork (native SKA-Low beams via hyperbeam ska-port, EveryBeam backend)
variable "HYPERDRIVE_REPO" { default = "https://github.com/AlecThomson/mwa_hyperdrive.git" }
variable "HYPERDRIVE" { default = "0051b175e42b1fee8f31b3cbd997b55c52a78f85" }
# Phase 0b optimised beams; only built by the hyperdrive-opt target
variable "HYPERDRIVE_OPT" { default = "ska-beam-perf" }

# hyperbeam ska-port (the commit hyperdrive's Cargo.lock pins), for the Python wheel
variable "HYPERBEAM_REPO" { default = "https://github.com/AlecThomson/mwa_hyperbeam.git" }
variable "HYPERBEAM" { default = "11368b9cce2b6df92795d5e95695b846492561ff" }

# https://gitlab.com/ska-telescope/sdp/ska-sdp-func (GPU w-stacking gridder; gpu target only)
variable "SDP_FUNC" { default = "78f421b6f2d5b441e01fc9d347727737e5f73ec6" }

# Python packages (PyPI). NUMPY is also what casacore's casa_python3 is
# compiled against, so the two always match.
variable "NUMPY" { default = "2.5.5" }
variable "PYTHON_CASACORE" { default = "3.8.1" }
variable "DUCC0" { default = "0.42.0" }
variable "H5PY" { default = "3.16.0" }
variable "CASADATA" { default = "2025.9.22" }
variable "PYYAML" { default = "6.0.4" }
variable "CUPY" { default = "14.2.0" }

# Rust for hyperdrive and hyperbeam (both need >= 1.88)
variable "RUST_TOOLCHAIN" { default = "1.100.1" }

# casacore measures data. ASTRON serves only the latest copy; changing
# MEASURES_REFRESH downloads it again (CI uses the month).
variable "MEASURES_URL" { default = "https://www.astron.nl/iers/WSRT_Measures.ztar" }
variable "MEASURES_REFRESH" { default = "" }

# --- Build settings -------------------------------------------------------------

# cpu or gpu
variable "TARGET" { default = "gpu" }
# Override the target's -march / CUDA arch (never "native": that would tune
# for the build machine)
variable "MARCH" { default = "" }
variable "CUDA_ARCH" { default = "" }

# Comma-separated tag suffixes: tags are <target>-<suffix>
variable "TAGS" { default = "dev" }
variable "REGISTRY" { default = "ghcr.io/alecthomson/ska-low-gpu-benchmarks" }

# Registry build cache; empty for local builds
variable "CACHE_REF" { default = "" }
variable "CACHE_PUSH" { default = false }
# Empty: main's cache. Set (e.g. "pr-12") to write a separate cache that is
# read before main's, so a branch never overwrites main's cache.
variable "CACHE_SCOPE" { default = "" }
# Another scope to read (never written), e.g. the merged pull request's
# "pr-12" for the run on main after a merge, so it reuses that PR's build.
variable "CACHE_FROM_SCOPE" { default = "" }

# Commit recorded in the images (set by CI for published images)
variable "REVISION" { default = "" }

# --- Helpers --------------------------------------------------------------------

function "tags" {
  params = [name]
  result = [for t in split(",", TAGS) : "${REGISTRY}/${name}:${TARGET}-${trimspace(t)}"]
}

function "cache_from" {
  params = [name]
  result = CACHE_REF == "" ? [] : concat(
    CACHE_SCOPE == "" ? [] : ["type=registry,ref=${CACHE_REF}:${name}-${TARGET}-${CACHE_SCOPE}"],
    CACHE_FROM_SCOPE == "" ? [] : ["type=registry,ref=${CACHE_REF}:${name}-${TARGET}-${CACHE_FROM_SCOPE}"],
    ["type=registry,ref=${CACHE_REF}:${name}-${TARGET}"],
  )
}

function "cache_to" {
  params = [name]
  result = CACHE_REF != "" && CACHE_PUSH ? ["type=registry,ref=${CACHE_REF}:${name}-${TARGET}${CACHE_SCOPE == "" ? "" : "-${CACHE_SCOPE}"},mode=max,ignore-error=true"] : []
}

function "git" {
  params = [url, ref]
  result = "${url}#${ref}"
}

# --- Groups ---------------------------------------------------------------------

group "default" {
  targets = ["oskar", "astron", "hyperdrive", "python"]
}

# The shared stages, built first in CI so the image jobs start from their cache
group "base" {
  targets = ["core", "rust-build"]
}

# --- Shared stages --------------------------------------------------------------

target "_common" {
  args = {
    TARGET       = TARGET
    GPU           = TARGET == "cpu" ? "none" : "cuda"
    MARCH         = MARCH != "" ? MARCH : (TARGET == "cpu" ? "znver3" : "sapphirerapids")
    CUDA_ARCH     = TARGET == "cpu" ? "" : (CUDA_ARCH != "" ? CUDA_ARCH : "90")
    BUILD_IMAGE   = TARGET == "cpu" ? UBUNTU_IMAGE : CUDA_DEVEL_IMAGE
    RUNTIME_IMAGE = TARGET == "cpu" ? UBUNTU_IMAGE : CUDA_RUNTIME_IMAGE
    NUMPY         = NUMPY
    REVISION      = REVISION
  }
  labels = {
    "org.opencontainers.image.source"   = "https://github.com/AlecThomson/ska-low-gpu-benchmarks"
    "org.opencontainers.image.revision" = REVISION
    "io.github.sksgpu.target"          = TARGET
    "io.github.sksgpu.casacore"         = CASACORE
    "io.github.sksgpu.everybeam"        = EVERYBEAM
  }
}

target "_base" {
  inherits = ["_common"]
  context  = "containers/base"
  args = {
    MEASURES_URL     = MEASURES_URL
    MEASURES_REFRESH = MEASURES_REFRESH
    RUST_TOOLCHAIN   = RUST_TOOLCHAIN
  }
}

# Only the stages that compile casacore and EveryBeam get their sources, so
# changing either leaves build-base and runtime-base unchanged.
target "_core" {
  inherits = ["_base"]
  contexts = {
    casacore-src  = git("https://github.com/casacore/casacore.git", CASACORE)
    everybeam-src = git("https://git.astron.nl/RD/EveryBeam.git", EVERYBEAM)
  }
  args = {
    CASACORE  = CASACORE
    EVERYBEAM = EVERYBEAM
  }
}

target "core-build" {
  inherits   = ["_core"]
  target     = "core-build"
  cache-from = cache_from("core-build")
  cache-to   = cache_to("core-build")
}

target "core" {
  inherits   = ["_core"]
  target     = "core"
  cache-from = cache_from("core")
  cache-to   = cache_to("core")
}

target "rust-build" {
  inherits   = ["_core"]
  target     = "rust-build"
  cache-from = cache_from("rust-build")
  cache-to   = cache_to("rust-build")
}

# --- Images -----------------------------------------------------------------------

target "oskar" {
  inherits = ["_common"]
  context  = "containers/oskar"
  contexts = {
    core-build = "target:core-build"
    core       = "target:core"
    oskar-src  = git("https://github.com/OxfordSKA/OSKAR.git", OSKAR)
  }
  args       = { OSKAR = OSKAR }
  tags       = tags("oskar")
  cache-from = cache_from("oskar")
  cache-to   = cache_to("oskar")
  labels     = { "io.github.sksgpu.oskar" = OSKAR }
}

target "astron" {
  inherits = ["_common"]
  context  = "containers/astron"
  contexts = {
    core-build    = "target:core-build"
    core          = "target:core"
    aoflagger-src = git("https://gitlab.com/aroffringa/aoflagger.git", AOFLAGGER)
    idg-src       = git("https://git.astron.nl/RD/idg.git", IDG)
    dp3-src       = git("https://git.astron.nl/RD/DP3.git", DP3)
    wsclean-src   = git("https://gitlab.com/aroffringa/wsclean.git", WSCLEAN)
  }
  args = {
    AOFLAGGER = AOFLAGGER
    IDG       = IDG
    DP3       = DP3
    WSCLEAN   = WSCLEAN
  }
  tags       = tags("astron")
  cache-from = cache_from("astron")
  cache-to   = cache_to("astron")
  labels = {
    "io.github.sksgpu.aoflagger" = AOFLAGGER
    "io.github.sksgpu.idg"       = IDG
    "io.github.sksgpu.dp3"       = DP3
    "io.github.sksgpu.wsclean"   = WSCLEAN
  }
}

target "hyperdrive" {
  inherits = ["_common"]
  context  = "containers/hyperdrive"
  contexts = {
    rust-build     = "target:rust-build"
    core           = "target:core"
    hyperdrive-src = git(HYPERDRIVE_REPO, HYPERDRIVE)
  }
  args       = { HYPERDRIVE = HYPERDRIVE }
  tags       = tags("hyperdrive")
  cache-from = cache_from("hyperdrive")
  cache-to   = cache_to("hyperdrive")
  labels     = { "io.github.sksgpu.hyperdrive" = HYPERDRIVE }
}

# The same recipe at the Phase 0b branch (not in the default group)
target "hyperdrive-opt" {
  inherits = ["hyperdrive"]
  contexts = {
    hyperdrive-src = git(HYPERDRIVE_REPO, HYPERDRIVE_OPT)
  }
  args       = { HYPERDRIVE = HYPERDRIVE_OPT }
  tags       = tags("hyperdrive-opt")
  cache-from = concat(cache_from("hyperdrive-opt"), cache_from("hyperdrive"))
  cache-to   = cache_to("hyperdrive-opt")
  labels     = { "io.github.sksgpu.hyperdrive" = HYPERDRIVE_OPT }
}

target "python" {
  inherits = ["_common"]
  context  = "containers/python"
  contexts = {
    rust-build    = "target:rust-build"
    core          = "target:core"
    hyperbeam-src = git(HYPERBEAM_REPO, HYPERBEAM)
    sdp-func-src  = git("https://gitlab.com/ska-telescope/sdp/ska-sdp-func.git", SDP_FUNC)
  }
  args = {
    HYPERBEAM       = HYPERBEAM
    SDP_FUNC        = SDP_FUNC
    PYTHON_CASACORE = PYTHON_CASACORE
    DUCC0           = DUCC0
    H5PY            = H5PY
    CASADATA        = CASADATA
    PYYAML          = PYYAML
    CUPY            = CUPY
  }
  tags       = tags("python")
  cache-from = cache_from("python")
  cache-to   = cache_to("python")
  labels = {
    "io.github.sksgpu.hyperbeam"       = HYPERBEAM
    "io.github.sksgpu.python-casacore" = PYTHON_CASACORE
    "io.github.sksgpu.ducc0"           = DUCC0
  }
}
