# Methodology

## Array and substations

Station positions and rotations come from `ska-ost-array-config`
(`LowSubArray("AA2")`: 68 stations, none in the core). Element layouts come
from its copy of ska-low-tmdata where it has them (the S8, S9 and S10
clusters). Other stations use the `S8-1` layout, rotated to their own angle.

Substation centres come from the package's templates: `LOW_SUBSTATION_18M`
(4 per station) and `LOW_SUBSTATION_12M` (9 per station). Each of a station's
256 elements is assigned to its nearest substation, so each element feeds
exactly one substation beamformer. Each substation is written as its own OSKAR
station, so the Measurement Set's `PHASED_ARRAY` table, which EveryBeam and
hyperdrive read, describes it exactly.

| Variant | Stations | Baselines |
|---|---|---|
| `aa2` | 68 | 2,278 |
| `aa2_sub18_s` (18 m substations on S8/S9/S10) | 116 | 6,670 |
| `aa2_sub12_s` (12 m substations on S8/S9/S10) | 196 | 19,110 |
| `aa2_sub18_all` (18 m substations everywhere) | 272 | 36,856 |

These variants are the baseline-count axis of the sweeps.

## Channel width and integration time

Each dataset uses the largest whole multiples of SKA-Low's native resolution
(5.425 kHz, 0.849 s) that keep bandwidth smearing and time smearing to at most
1% amplitude loss each (`observation.yaml`). The loss is evaluated for a source
at the station beam's half-power radius, on the longest baseline, at the top of
the band. The amplitude is sinc(x), with

- bandwidth: x = π Δν B θ / c
- time: x = π ω_E B θ Δt / λ

For AA2 (65 km baselines) this gives about 10.85 kHz and 0.849 s. Sweeps are
therefore given as bandwidth and duration; the numbers of channels and
timesteps follow from them.

## Making the comparison fair

- **Same inputs.** Every tool reads the same staged Measurement Set and the
  same sky-model components. The sky model is written in OSKAR, BBS and
  hyperdrive formats from one source list. Each file holds exactly N
  components, and hyperdrive's source veto is off so that it drops none.
- **Same storage.** A run's data (and its outputs) goes on the node's local disk
  if the dataset and its working files fit the local quota (`fast_quota_gb`),
  else on shared scratch: set by size alone, so a run and its counterpart on the
  other node type use the same storage. If a node's local disk is full with
  other jobs' files, the run goes to shared scratch anyway and is recorded as
  `scratch-fallback`; `sksgpu status` lists those so they can be re-run.
- **Same models.** hyperbeam/hyperdrive and EveryBeam use matching beam models.
  The beam is evaluated at the same cadence: DP3's `beam_interval` against
  hyperdrive's knot spacing and once per timeblock. The solution interval,
  iteration limit (200), stop threshold (1e-8), one solution per channel and
  uv-cut (below) are shared; each tool stops
  when converged or at the limit, and every run records its iteration count
  (`iterations_max`), so time per iteration and time to solution can both be
  compared.
- **Same baselines.** Every calibrator (DDECal, GainCal, hyperdrive) ignores
  baselines shorter than `calibration.uv_min_lambda` = 250λ: DP3's
  `uvlambdamin`, hyperdrive's `--uvw-min 250l` (replacing hyperdrive's own
  default of 50λ, where DP3's is none). 250λ sits in the gap between AA1/AA2's
  clusters: the longest baseline within a cluster is 147 m (70λ at 143 MHz),
  the shortest between clusters 3127 m (1460λ at 140 MHz). So every baseline
  within a cluster, and so within a station (between its substations), is
  left out: the sky model can't constrain them (extended and diffuse emission
  dominates there), and fitting them pulls the solutions. A test
  (`test_calibration_uv_cut_falls_in_the_cluster_gap`) checks the gap for
  every array and tier band; recheck the cut if the band moves far from
  140 MHz.
- **Same beam code.** hyperdrive with `--beam-type everybeam` runs EveryBeam,
  as DP3 does. Comparing it with hyperdrive's own beam separates the speed of
  the beam code from the speed of the predict and solve.
- **DP3 on the CPU only.** DP3 on the GPU isn't benchmarked. Its only CUDA
  solver is a diagonal one (XX and YY only) that offloads the solve but not
  the predict or the beam. At the pinned DP3 commit it doesn't build;
  `containers/astron/dp3-cuda-solver.patch` ports it to the current solver
  interface, and with that port it didn't recover the simulated gains in the
  smoke test (amplitude errors of 7–42%, phase errors of 13–53°, on every
  station), where DP3 on the CPU and hyperdrive on the GPU did. Whether that
  is upstream's solver or the port is untested, so this is not a statement
  about DP3's GPU support. DP3 runs on the CPU (full-Jones); the GPU
  calibration numbers are hyperdrive's.
- **Same cores.** CPU and GPU runs get the same number of cores (32); GPU runs
  also get one GPU. Nodes aren't allocated exclusively, so each run records the
  node's load average. Each row also records the CPU and GPU models, the cores
  and GPUs allocated, and the image's compiler flags (`/opt/sksgpu-build.json`).
- **Speedup and allocation, no price.** The speedup is CPU wall time / GPU
  wall time. The report applies no price to a GPU: it gives each run's
  allocation (cores, GPUs) and core-hours and GPU-hours, and, for each pair,
  the GPU worth: how many cores one GPU is worth, `(cpu_s × cpu_cores − gpu_s × gpu_cores) /
  (gpu_s × gpus)`. The GPU run is cheaper for any GPU priced below it (one
  GPU-hour costing fewer core-hours), so readers can apply their own price.
  The pipeline projection reports the same.
- **Builds for the hardware.** Every compiled tool is built from source for the
  target CPU (`-march`, Rust `target-cpu`, ducc0 from source) and, for GPU
  images, the target GPU architecture (see
  [containers/README.md](../containers/README.md)).
- **Timing.** Each run starts with one untimed warm-up, then reports the median
  and interquartile range of at least 3 repeats. Wall time is the main number.
  Stage times reported by the tools are kept too (WSClean's job timings:
  invert, predict, psf, deconvolution, reorder; DP3 per step; hyperdrive per
  stage), with GPU utilisation, power and energy, and CPU package energy (RAPL)
  where it can be read. `sksgpu reparse` reads them again from the kept logs
  after a parser fix.
- **I/O.** Datasets are copied from the shared disk (`storage.archive`) to
  node-local storage (`storage.fast`) before timing. A read-only DP3 pass over
  each dataset gives the I/O floor.
- **Correctness.** A run counts only if its output is right:
  - calibration: the solved gains reproduce the data from the true model on
    the baselines calibrated with (those above the uv-cut):
    median |Ĝ_p V Ĝ_q^H − D| / median |D| ≤ 5% over all four correlations,
    with V the true model (the data with the simulated gains removed; the
    data are noiseless). This is the test that doesn't depend on a solver's
    conventions. The diagonal amplitude and phase errors against the simulated
    gains (after fixing the phase reference to one station), per station and
    per polarisation, are recorded as diagnostics. They can differ from the
    truth while the data are fitted as well: on substation arrays the
    relative X/Y phase of a group of substations is only weakly constrained
    by the longer baselines, so such a solution is an equivalent one, not a
    wrong one. Only calibrations with the simulation's beam (`analytic`) are
    judged, and only in tier S, whose data are noiseless and whose sky is the
    model (`judge_gains`). With other beams the gains absorb the beam
    difference; in tiers M and L, noise and a model of 100–10,000 of the
    sky's 200,000 sources bias the gains by a few per cent, the same for
    every tool. There the errors and residuals are recorded, not judged;
  - other tasks: the outputs exist and aren't empty.

  Runs that fail are left out of the tables, fits and projections, and are
  listed in the report. Each run has a time limit for all its executions
  (`cluster.timeout_s`, 23 h, under the tasks' 24 h; never more than the
  Slurm task has left, minus 10 minutes). A run that exceeds it is recorded
  as a timeout (longer than the limit), a result that isn't re-run.

## Beam models and substations

- **`eep-sph` runs only on arrays without substations** (`aa2`, `smoke_nosub`).
  The FEKO model has a separate pattern for each of a full station's 256
  elements. A substation holds a subset of them, and nothing in the Measurement
  Set says which: hyperbeam refuses such a station, and EveryBeam would number
  its elements 0..n-1 and use the wrong patterns. The substation axes are
  measured with the `analytic` and `eep-grid` beams, which are the same for
  every element.
- **Thread pinning (fixed 2026-12-13).** The `astron` image set
  `OMP_PROC_BIND=true`. OpenMP then pins the process's main thread to one CPU
  when it starts, and every thread started from it after that inherits that CPU:
  DP3, wgridder and Radler ran on about one core whatever `numthreads`/`-j`
  said (`cpu_percent` ~100%); only IDG's own OpenMP threads spread out. Every
  container run now gets `OMP_PROC_BIND=false`, and results from before the fix
  for runs in that image are re-run (`sksgpu mark --container astron --rerun`).
- **WSClean threads.** `-j` is WSClean's whole thread budget, and with one
  image (one channel, Stokes I) the gridder gets all of it: wgridder and IDG
  both run with `-j` threads. `-parallel-gridding` would only split those threads
  between images we don't have, and `-parallel-reordering` works across
  Measurement Sets (we have one), so neither is used. Radler's minor loop is a
  serial chain of components, so clean uses `-parallel-deconvolution
  <clean.parallel_deconvolution>` (1024 by default) on larger images, as a
  pipeline would; every gridder gets the same setting. Gridding-only runs use
  about one core even with 32 threads available: most of their time is reading
  and weighting the data around the gridding kernel.
- **Host control.** The GPU nodes have a different CPU from the CPU nodes, and
  WSClean's deconvolution and data handling run on the CPU whatever the
  gridder. So the clean task also runs the CPU gridders on a GPU node
  (`variant` `gpu-node`, in the GPU array, with the same GPU image and WSClean build, a CPU gridder selected): GPU vs CPU gridder
  on the same host is the gridder alone, and the same CPU gridder on both node
  types is the host. These runs are never counted as GPU results; they are in
  `host_control.csv` and the report's "Same tools on both node types".
- **A-terms use the `analytic` beam only.** WSClean 3.8 can only select
  EveryBeam's default element model for an OSKAR telescope, which is
  `oskar_dipole_cos`.
- **Same beam cadence.** DP3 evaluates the beam every `beam_cadence.time_interval_s`
  (`beam_interval`), as hyperdrive does once per timeblock.

## Scaling and projection

- For each one-at-a-time sweep, a power law T ∝ x^b is fitted per axis. The
  exponent b shows how a tool scales with baselines, sources, channels and
  image size.
- For each task, tool, device and beam model, a work model T = t0 + Σ c_k W_k
  with non-negative coefficients is fitted:
  - calibration and predict: W = {n_vis, n_vis · n_src}
  - gridding: W = {n_vis, N_pix² log N_pix}
- The projection sums repeats × T over the scenarios in
  `pipeline_projection.yaml`, using the fastest fitted tool per device. It
  extrapolates to AA* and AA4 station counts with baselines ∝ N². These are
  extrapolations from fits, and the report labels them as such.

## The sky

The simulated sky comes from one of three sources, set by `skymodel.source`
or `--sky`:

- **`trecs`** (the default): T-RECS (Bonaldi et al. 2019), simulated
  star-forming galaxies and AGN, fetched with `sksgpu trecs fetch`.
  - T-RECS gives fluxes from 150 MHz upwards. Each source's spectrum is the
    power law through its two lowest frequencies, extended below 150 MHz.
  - The published catalogues cover less sky than a wide SKA-Low field, which
    substations widen to roughly 10–15° at 100 MHz. The patch is therefore
    repeated across the field, each copy rotated and flipped at random.
    Repeated sources would matter for imaging, but not for timing.
- **`catalogue`**: your own source catalogue, e.g. GLEAM-X. With
  `faint.enabled`, T-RECS fills in the sources fainter than the catalogue's
  completeness limit:
  - The completeness flux S_c is where the catalogue's source counts per
    logarithmic flux bin (dN/dlogS) peak and start falling, measured over the
    field at `ref_freq_hz`. Above S_c the sky is the catalogue; below it, it is
    T-RECS, so no source is counted twice.
  - T-RECS sources are added brightest first until the sky holds
    `selection.max_components_sim` components. That sets the faintest flux
    included.

  Both fluxes are recorded in `skymodel_meta.json`. The calibration models are
  still the brightest N catalogue sources, as in a real calibration, which
  never models the faint sky.
- **`synthetic`**: random power-law sources, for tests without data.

Runtime depends on the number of components, not their brightness, so the
scaling results hold for any of these skies. The faint population makes the
data more realistic, because unmodelled flux changes how many iterations
calibration takes. It also gives the predict sweep a realistic upper end.

### Catalogues you can't share

`skymodel.py` reads only the configured columns of a catalogue, and logs only
counts, flux totals and the file's SHA-256, never its rows. The catalogue's
path and column names can stay in the git-ignored `.env` and
`config/skymodel.local.yaml`, and `.gitignore` blocks catalogue and sky-model
files. The results hold the sky's statistics (`skymodel_meta.json`), not its
sources.
