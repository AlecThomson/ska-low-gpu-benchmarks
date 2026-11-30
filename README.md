# SKA-Low AA2 + substations: GPU vs CPU task benchmarks

How much faster are GPU tools than CPU tools for representative SKA-Low
processing tasks, at AA2 with substations, and how does that scale when the
task repeats in a pipeline or the array grows?

We simulate AA2 (+ substation) observations with OSKAR, then time a small set
of tasks, each with CPU and GPU tools on the same data. We don't run a full pipeline.
Every result is reported **parametrically**: runtime and throughput against
baselines, channels, timesteps, sky components, image size and beam model.

| Task | CPU | GPU |
|---|---|---|
| DI calibration (sky model + SKA-Low beam) | DP3 DDECal + EveryBeam; hyperdrive `--cpu` | DP3 DDECal (CUDA solver); hyperdrive (CUDA) |
| DI calibration control (same beam code) | hyperdrive `--beam-type everybeam --cpu` | hyperdrive `--beam-type everybeam` |
| Sky-model predict + subtract | DP3 Predict; hyperdrive `vis-subtract --cpu`; OSKAR | hyperdrive `vis-subtract`; OSKAR |
| SKA-Low beam evaluation | EveryBeam; hyperbeam | hyperbeam (CUDA) |
| Gridding / degridding | WSClean wgridder; IDG CPU | IDG GPU / hybrid |
| IDG with beam a-terms | IDG CPU | IDG GPU |
| w-gridder kernel (in memory) | ducc0 | ska-sdp-func |
| I/O baseline | DP3 (read only) | n/a |

The beam model is a sweep axis: `none`, `analytic` (`oskar_dipole_cos`),
`eep-grid` (`gridded_eep`) and `eep-sph` (`skalow_feko`). hyperdrive and
hyperbeam use the SKA-Low beams from
[`AlecThomson/mwa_hyperbeam@ska-port`](https://github.com/AlecThomson/mwa_hyperbeam/tree/ska-port),
which match EveryBeam's. Channel width and integration time come from a
smearing limit, not a fixed choice; see [docs/methodology.md](docs/methodology.md).

## Quick start (a Slurm cluster with CPU and GPU nodes)

Everything is launched from a **login node**: the CPU nodes and the GPU nodes
are assumed to be one Slurm instance, so no step needs another login node or
an interactive session. Site specifics (partitions, QOS, modules, storage
roots) go in a git-ignored site profile, `config/site.yaml`
([`config/site.example.yaml`](config/site.example.yaml)), or `.env`.

- **Code** goes on a persistent disk that both node types can see (e.g. a project disk; a small-quota `$HOME` that the GPU nodes don't mount won't do).
- **Data** goes on a shared disk, `$SKSGPU_DATA`: datasets, models, containers and results.

**0. Set up** (once). Keep uv's cache and its Python installs off `$HOME` too. Add
these to `~/.bashrc` (uv reads them before `sksgpu` starts, so they can't go in `.env`):

```bash
export UV_CACHE_DIR=<work disk>/uv-cache
export UV_PYTHON_INSTALL_DIR=<work disk>/uv-python
```

Then clone and install:

```bash
cd <work disk> && git clone https://github.com/AlecThomson/ska-low-gpu-benchmarks && cd ska-low-gpu-benchmarks
uv sync --python-preference only-managed  # venv whose Python lives under UV_PYTHON_INSTALL_DIR, visible from GPU nodes
cp .env.example .env                      # then fill it in (it's git-ignored)
cp config/site.example.yaml config/site.yaml   # optional: partitions, QOS, storage (git-ignored)
```

Jobs call the venv's `sksgpu` directly, so compute nodes don't need `uv`.
`sksgpu preflight` warns if the venv's Python is somewhere the GPU nodes can't see.

In `.env`, the account and the data root are required:

```bash
SKSGPU_SLURM_ACCOUNT=<one of your accounts>    # sacctmgr show assoc user=$USER format=cluster,account%30
SKSGPU_DATA=<shared disk>                      # seen by every node
SKSGPU_LOCAL=<node-local disk>                 # per-job staging (default /tmp)
SKSGPU_SLURM_PARTITION_CPU=                    # empty -> the default partition
SKSGPU_SLURM_PARTITION_GPU=gpu
SKSGPU_SLURM_QOS_SMALL=                        # QOS for the smoke test, tier S, probes
SKSGPU_MODULES=apptainer                       # module load'ed in every job
SKSGPU_SIF=$SKSGPU_DATA/sksgpu/sif
SKSGPU_BEAMDATA=$SKSGPU_DATA/sksgpu/beamdata   # skalow/ (FEKO h5) + eep_grid.h5
SKSGPU_CATALOGUE=<your source catalogue>       # optional: only for --sky catalogue
```

**1. Check what the compute nodes can see.** This submits two tiny jobs, one
CPU and one GPU, and waits for them:

```bash
uv run sksgpu probe
```

It reports, for both node types:
- whether the repo, the venv's Python, `.env`, the data root, the container and beam-data directories, apptainer and the GPU are visible;
- how much space the node-local disk (`storage.fast`) has.

If the compute nodes can't see the clone at all, `submit` automatically mirrors the code to
`<storage.archive>/code` (`cluster.mirror_code: auto` in `config/tools.yaml`).

**2. Get the containers.** Compute nodes often have no internet, so GitHub
Actions builds the images for both targets (`cpu`: `-march=znver3`; `gpu`:
`-march=sapphirerapids` + CUDA 90) and publishes them on `ghcr.io`. Pull them
on the login node (see [containers/README.md](containers/README.md); for other
CPUs, rebuild with `MARCH` set):

```bash
containers/pull.sh
```

**3. The sky.** The simulated sky is
[T-RECS](https://github.com/abonaldi/TRECS) (Bonaldi et al. 2019): simulated
star-forming galaxies and AGN down to sub-µJy fluxes. Download its catalogue
from the CDS once, on a node with internet access:

```bash
uv run sksgpu trecs fetch          # --list shows the files and their columns first
```

It tries the CDS and then its VizieR mirrors. If they're all unreachable, add
another mirror, or a directory holding a copy you got elsewhere, with `--url`.

To simulate your own source catalogue instead (e.g. GLEAM-X), set
`SKSGPU_CATALOGUE`, map its columns (see `config/skymodel.yaml`) and use
`--sky catalogue`. With `SKSGPU_FAINT=true`, T-RECS then adds the sources
fainter than the catalogue's completeness limit (see
[docs/methodology.md](docs/methodology.md#the-sky)).

**4. Smoke test.** This is a tiny simulation that runs every task once and
writes a pass/fail matrix to the job log. It catches configuration and
data-assumption mistakes in minutes:

```bash
uv run sksgpu submit --step smoke                   # T-RECS sky; --sky catalogue for your catalogue
```

The job runs `sksgpu smoke` on a GPU node. To run it interactively instead:

```bash
salloc -A <account> -p <gpu partition> --gres=gpu:1 -c 16 --mem=32G -t 1:00:00
```

```bash
uv run sksgpu smoke
```

**5. Run a tier.** `M` is the main benchmark, `L` adds bigger points:

```bash
uv run sksgpu plan --tier M               # runs, datasets and their sizes
```

```bash
uv run sksgpu submit --step all --tier M
```

`--step all` submits:
- the simulation as one GPU job (telescope and sky models, then the datasets);
- then the CPU and GPU benchmark arrays, which wait for it.

`--step sim` and `--step arrays` submit the parts separately.

**6. Collect and report:**

```bash
uv run sksgpu collect --tier M            # scratch -> results/M (git-tracked)
```

```bash
uv run sksgpu report --tier M             # results/M/summary.md + CSVs + plots
```

Runs are resumable, so after a failure or a time-out, `submit` again and only the missing runs execute.

**Run shape:**
- CPU and GPU runs get the same number of cores (32); the GPU run adds one GPU.
- No whole-node allocations.
- The report gives the wall-time speedup, and a cost-normalised speedup using the cluster's billing weights (CPU 1, GPU 6 per hour).

## Layout

```
config/       array (AA2 + substation variants), observation, sizes (tiers/sweeps), tools
              (cluster, storage, containers, versions), skymodel (catalogue schema), pipeline_projection
src/sksgpu/   telescope, skymodel, averaging, datasets, simulate, planner, runner, storage, slurm,
              parsers, validate, kernels, tasks/*, analysis/*
containers/   Dockerfiles (built with docker-bake.hcl by the GitHub workflow), smoke.sh, pull.sh
docs/         methodology, smoke-test checklist
results/      collected JSONL + reports (one directory per tier)
```

## Development

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run pytest
```

The tests run anywhere, without GPUs or tools. They use synthetic data and a
hand-built Measurement Set.
