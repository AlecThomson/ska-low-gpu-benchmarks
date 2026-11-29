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

## Quick start (CPU nodes / GPU nodes)

Everything is launched from **`login node`**. CPU nodes (CPU nodes,
partition `cpu`) and GPU nodes (GPU nodes, partition `gpu`) are one Slurm instance,
so no step needs another login node or an interactive session.

- **Code** goes on a persistent disk that both node types can see, e.g. a project work disk. `$HOME` has a small inode quota, and the GPU nodes GPU nodes don't mount it.
- **Data** goes on `$SKSGPU_DATA`: datasets, models, containers and results.

**0. Set up** (once). Keep uv's cache and its Python installs off `$HOME` too. Add
these to `~/.bashrc` (uv reads them before `sksgpu` starts, so they can't go in `.env`):

```bash
export UV_CACHE_DIR=<work disk>/uv-cache
export UV_PYTHON_INSTALL_DIR=<work disk>/uv-python
```

Then clone and install:

```bash
cd <work disk> && git clone https://github.com/AlecThomson/ska-low-substation-gpu-tests && cd ska-low-substation-gpu-tests
uv sync --python-preference only-managed  # venv whose Python lives under UV_PYTHON_INSTALL_DIR, visible from GPU nodes
cp .env.example .env                      # then fill it in (it's git-ignored)
```

Jobs call the venv's `sksgpu` directly, so compute nodes don't need `uv`.
`sksgpu preflight` warns if the venv's Python is somewhere the GPU nodes can't see.

In `.env`, only the account is required. The rest has defaults for this cluster:

```bash
SKSGPU_SLURM_ACCOUNT=<one of your accounts>    # sacctmgr show assoc user=$USER format=cluster,account%30
SKSGPU_SLURM_PARTITION_CPU=                    # empty -> cpu
SKSGPU_SLURM_PARTITION_GPU=gpu                 # or gpu (<=2 h) / gpu (<=1 d)
SKSGPU_SLURM_QOS_SMALL=express                 # smoke test, tier S, probes, container builds
SKSGPU_MODULES=apptainer                       # module load'ed in every job and build
SKSGPU_SIF=$SKSGPU_DATA/sksgpu/sif
SKSGPU_BEAMDATA=$SKSGPU_DATA/sksgpu/beamdata   # skalow/ (FEKO h5) + eep_grid.h5
SKSGPU_CATALOGUE=<path to the GLEAM-X catalogue>   # restricted: stays on the cluster
```

**1. Check what the compute nodes can see.** This submits two tiny express
jobs, one CPU and one GPU, and waits for them:

```bash
uv run sksgpu probe
```

It reports, for both node types:
- whether the repo, the venv's Python, `.env`, `$SKSGPU_DATA`, the container and beam-data directories, apptainer and the GPU are visible;
- how much space `$SKSGPU_LOCAL` has.

If the compute nodes can't see the clone at all, `submit` automatically mirrors the code to
`$SKSGPU_DATA/sksgpu/code` (`cluster.mirror_code: auto` in `config/tools.yaml`).

**2. Get the containers.** The compute nodes have no internet, so GitHub Actions
builds the images for both clusters (`znver3` for CPU nodes; `sapphirerapids` +
CUDA 90 for GPU nodes) and pushes them to `ghcr.io`. Pull them on the login node.
The first time, log in with a GitHub token (classic) that has the `read:packages`
scope (see [containers/README.md](containers/README.md)):

```bash
module load apptainer
```

```bash
apptainer registry login --username <github user> docker://ghcr.io
```

```bash
containers/pull.sh
```

**3. Smoke test.** This is a tiny simulation that runs every task once and
writes a pass/fail matrix to the job log. It catches configuration and
data-assumption mistakes in minutes:

```bash
uv run sksgpu submit --step smoke --synthetic-sky   # then without --synthetic-sky to exercise the catalogue path
```

The job runs `sksgpu smoke` on a GPU node. To run it interactively instead:

```bash
salloc -A <account> -p gpu --qos=express --gres=gpu:1 -c 16 --mem=32G -t 1:00:00
```

```bash
uv run sksgpu smoke --synthetic-sky
```

**4. Run a tier.** `M` is the main benchmark, `L` adds bigger points:

```bash
uv run sksgpu plan --tier M               # runs, datasets and their sizes
```

```bash
uv run sksgpu submit --step all --tier M
```

`--step all` submits:
- the simulation as one GPU job (telescope and sky models, then the datasets);
- then the CPU (`cpu`) and GPU (`gpu`) benchmark arrays, which wait for it.

`--step sim` and `--step arrays` submit the parts separately.

**5. Collect and report:**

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
hand-built Measurement Set, and never the GLEAM-X catalogue.
