# SKA-Low GPU benchmarks

Benchmarks of CPU and GPU tools for SKA-Low calibration, sky-model prediction,
beam evaluation and imaging, on simulated AA2 data with and without
substations.

OSKAR simulates the observations. Each task then runs with a CPU tool and a GPU
tool on the same data, over a range of array sizes, bandwidths, observation
lengths, source counts, image sizes and beam models, so the results show how
each runtime scales.

| Task | CPU | GPU |
|---|---|---|
| DI calibration (sky model + SKA-Low beam) | DP3 DDECal and GainCal + EveryBeam; hyperdrive | hyperdrive (CUDA); DP3 is CPU only |
| DI calibration, same beam code in both tools | hyperdrive `--beam-type everybeam --cpu` | hyperdrive `--beam-type everybeam` |
| Sky-model predict + subtract | DP3 Predict; hyperdrive `vis-subtract --cpu`; OSKAR | hyperdrive `vis-subtract`; OSKAR |
| SKA-Low beam evaluation | EveryBeam; hyperbeam | hyperbeam (CUDA) |
| Gridding / degridding | WSClean wgridder; IDG CPU | IDG GPU / hybrid |
| IDG with beam a-terms | IDG CPU | IDG GPU |
| w-gridder kernel (in memory) | ducc0 | ska-sdp-func |
| I/O baseline | DP3 (read only) | n/a |

Beam models: `none`, `analytic` (EveryBeam's `oskar_dipole_cos`), `eep-grid`
(`gridded_eep`) and `eep-sph` (`skalow_feko`). hyperdrive and hyperbeam use the
SKA-Low beams from
[`AlecThomson/mwa_hyperbeam@ska-port`](https://github.com/AlecThomson/mwa_hyperbeam/tree/ska-port),
which match EveryBeam's. Each dataset uses the widest channels and longest
integrations that keep smearing losses to at most 1% (each in time and frequency) at the station beam's
half-power radius. [docs/methodology.md](docs/methodology.md) has the details.

## Requirements

- A Slurm cluster with CPU nodes and GPU nodes, all submitted to from one login node.
- Apptainer on the compute nodes.
- A disk that every node can see, for the code and the data.
- Internet access on the login node, to fetch the containers and the T-RECS sky. The compute nodes don't need it.

## Setup

uv's cache and Python installs must be on the shared disk too, so that GPU
nodes can run the venv. Add these to `~/.bashrc` (uv reads them before
`sksgpu` starts, so they can't go in `.env`):

```bash
export UV_CACHE_DIR=<shared disk>/uv-cache
export UV_PYTHON_INSTALL_DIR=<shared disk>/uv-python
```

Clone and install on the shared disk:

```bash
git clone https://github.com/AlecThomson/ska-low-gpu-benchmarks && cd ska-low-gpu-benchmarks
uv sync --python-preference only-managed
cp .env.example .env
```

Fill in `.env` (it's git-ignored). The account and the data directory are required:

```bash
SKSGPU_SLURM_ACCOUNT=<account>                 # sacctmgr show assoc user=$USER format=cluster,account%30
SKSGPU_DATA=<shared disk>                      # datasets, models, containers, results
SKSGPU_LOCAL=<node-local disk>                 # per-job staging (default /tmp)
SKSGPU_SLURM_PARTITION_CPU=                    # empty: the default partition
SKSGPU_SLURM_PARTITION_GPU=gpu
SKSGPU_SLURM_QOS_SMALL=                        # QOS for the smoke test, tier S and probes
SKSGPU_MODULES=apptainer                       # loaded in every job
SKSGPU_SIF=$SKSGPU_DATA/sksgpu/sif
SKSGPU_BEAMDATA=$SKSGPU_DATA/sksgpu/beamdata   # skalow/ (FEKO h5 files) and eep_grid.h5
```

Anything else about your cluster (job sizes, storage, apptainer binds) goes in
`config/site.yaml`, which is also git-ignored. Start from
[`config/site.example.yaml`](config/site.example.yaml).

To keep your site's settings in their own directory or repository instead,
point `SKSGPU_SITE` at it (e.g. in `~/.bashrc`). It can hold `site.yaml`,
`.env` and `<name>.local.yaml` overlays (such as `skymodel.local.yaml`), which
are then used in place of those in this repository. Jobs inherit the setting.

Jobs run the venv's `sksgpu` directly, so compute nodes don't need `uv`.
`sksgpu preflight` warns if GPU nodes can't see the venv's Python.

## Running

1. Check what the compute nodes can see. This submits one small CPU job and one
   small GPU job, and waits for them:

   ```bash
   uv run sksgpu probe
   ```

   It reports, for each node type, whether the repo, the venv, `.env`, the data
   directory, the containers, the beam data, apptainer and the GPU are visible,
   and how much node-local disk there is. If the nodes can't see the repo,
   `submit` copies the code to `<storage.archive>/code` and runs it from there.

2. Fetch the containers. GitHub Actions builds them for two targets, `cpu`
   (`-march=znver3`) and `gpu` (`-march=sapphirerapids`, CUDA arch 90). For
   other CPUs, rebuild with `MARCH` set (see
   [containers/README.md](containers/README.md)).

   ```bash
   containers/pull.sh
   ```

3. Fetch the sky. The default sky is
   [T-RECS](https://github.com/abonaldi/TRECS) (Bonaldi et al. 2019), simulated
   star-forming galaxies and AGN down to sub-µJy fluxes:

   ```bash
   uv run sksgpu trecs fetch       # --list shows the files and their columns first
   ```

   It downloads one tier of the release (`wide` by default; the tiers are
   separate simulations, so they aren't mixed), then keeps the sources above
   `trecs.min_flux_mjy` in a compact `prepared_<tier>.fits`. It finds which
   VizieR mirrors answer, times them (`sksgpu trecs mirrors` shows the
   ranking), and downloads each file in pieces from the fastest few at once
   (`--use-mirrors`, `--connections`). An interrupted download resumes. Pass
   `--url` to add a mirror, or a directory holding a copy.

   To use your own source catalogue instead (e.g. GLEAM-X), set
   `SKSGPU_CATALOGUE`, map its columns in `config/skymodel.yaml`, and run with
   `--sky catalogue`. Set `SKSGPU_FAINT=true` to add T-RECS sources below the
   catalogue's completeness limit ([details](docs/methodology.md#the-sky)).

4. Run the smoke test. It simulates two tiny noiseless datasets, runs every
   tool, device and beam model once, and checks the results (calibration must
   recover the simulated gains):

   ```bash
   uv run sksgpu submit --step smoke
   ```

   This submits the simulation, then a CPU and a GPU job array that run at the
   same time (CPU tools on CPU nodes, the CPUs their images are built for), then
   a small job that writes the pass/fail table to `results/S/smoke.md`. Follow
   it with `uv run sksgpu status --tier S --watch` (step 6).

   Or run it all in turn in an interactive GPU allocation (the CPU runs are
   skipped if the node's CPU isn't the one the `cpu` images are built for):

   ```bash
   salloc -A <account> -p <gpu partition> --gres=gpu:1 -c 16 --mem=32G -t 1:00:00
   ```

   ```bash
   uv run sksgpu smoke
   ```

5. Run a tier. A tier is a set of problem sizes: `S` is the smoke test, `M`
   the main benchmark and `L` adds larger datasets.
   [docs/tiers.md](docs/tiers.md) lists the arrays, bandwidths and
   observation lengths each one simulates.

   ```bash
   uv run sksgpu plan --tier M               # lists the runs and datasets
   ```

   ```bash
   uv run sksgpu submit --step all --tier M
   ```

   This submits a small CPU job that builds the telescope and sky models, then
   a GPU job array with one task per dataset still to simulate (side by side,
   the costliest first), then the CPU and GPU benchmark job arrays, which wait
   for them. `--step sim` and `--step arrays` submit them separately. Finished
   datasets and runs are skipped, so after a failure or a time-out, submit
   again. So are runs still waiting or running in an earlier array (`runs`
   shows them as `queued`), so submitting while arrays are queued doesn't
   queue them twice.

6. Follow it. `status` shows the Slurm jobs (with why any are pending), what
   each running task is on, how many runs per task and device have passed,
   failed or are still to run, and the latest failures. Each benchmark array
   has one task per run, so Slurm runs as many at once as it can; each running
   task's line shows its run and how long it has taken. Nothing is estimated. `--watch` keeps refreshing
   until every job is finished, also while Slurm doesn't answer (it says so) or
   a refresh fails; Ctrl-C stops it. Every minute, by default:

   ```bash
   uv run sksgpu status --tier M --watch
   ```

   The end of every failed or invalid run's log, without the noise:

   ```bash
   uv run sksgpu logs --tier M
   ```

   Every run's state (`to run`, `running`, `done`, `final` for a timeout,
   `needs re-run`, `skipped`) and why, e.g. "killed by Slurm: OUT_OF_MEMORY
   after repeat 1":

   ```bash
   uv run sksgpu runs --tier M --state needs-re-run
   ```

   Record a decision; `submit` follows it:

   ```bash
   uv run sksgpu mark --tier M <run id> ... --skip --reason "too slow at this size"
   ```

   Results go into one SQLite database (`storage.ledger`): each task writes
   every result into it as it's measured, and `submit`, `status`, `runs`,
   `logs` and `report` read it. Each task also writes its results to a file in
   the results directory, as a backup; `sksgpu import --tier M` loads any the
   database lacks (and is run by the commands above). `submit` submits exactly
   the runs that are to run or need a re-run.

7. Collect and report:

   ```bash
   uv run sksgpu collect --tier M --bundle   # results, tables, failure logs in results/M (+ a tarball)
   ```

   ```bash
   uv run sksgpu report --tier M             # results/M/summary.md, CSVs, plots and dashboard.html
   ```

   `results/M/dashboard.html` is one self-contained page to share: headline
   numbers per task first, then scaling along each sweep axis, an explorer of
   every CPU/GPU pair (same tool, or fastest tool per device) with each run's
   details, the runs not done and why, and the versions tested. Open it in a
   browser (the charts load Plotly from a CDN), send it, or publish it anywhere
   static.

CPU and GPU runs get the same number of cores (32); GPU runs also get one GPU.
The report gives each speedup in wall time and the allocations (cores, GPUs,
core-hours, GPU-hours), with no price for a GPU. For each CPU/GPU pair it gives
how many cores one GPU is worth ("GPU worth"): if a GPU-hour costs fewer core-hours, the GPU run is the cheaper one, so
readers can apply their own price.

## Layout

```
config/       array (AA2 + substation variants), observation, sizes (tiers and sweeps), tools
              (cluster, storage, containers, versions), skymodel, pipeline_projection
src/sksgpu/   telescope, skymodel, trecs, averaging, datasets, simulate, planner, runner,
              storage, slurm, parsers, validate, kernels, tasks/*, analysis/*
containers/   Dockerfiles (built with docker-bake.hcl), smoke.sh, pull.sh
docs/         methodology, tiers, smoke-test checklist
results/      collected results and reports, one directory per tier
```

## Development

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run pytest
```

The tests need no GPU and none of the tools: they use synthetic data and a
small hand-built Measurement Set.
