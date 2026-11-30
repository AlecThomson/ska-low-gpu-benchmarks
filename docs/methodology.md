# Methodology

## Array and substations

Station positions and rotations come from `ska-ost-array-config` (`LowSubArray("AA2")`,
68 stations, none in the core). Per-element layouts come from its copy of
ska-low-tmdata where they exist (S8/S9/S10 clusters). Other stations use a
template layout (`S8-1`) rotated to their own rotation angle.

Substation centres come from the package's official templates:
`LOW_SUBSTATION_18M` (4 per station) and `LOW_SUBSTATION_12M` (9 per station).
We then assign each station's 256 elements to its substations. The default is
`nearest`: an exclusive partition, as when each antenna feeds one substation
beamformer. Each substation becomes its own OSKAR station, so the MS
`PHASED_ARRAY` table that EveryBeam and hyperdrive read describes it exactly.

| Variant | Stations | Baselines |
|---|---|---|
| `aa2` | 68 | 2,278 |
| `aa2_sub18_s` (18 m on S8/S9/S10) | 116 | 6,670 |
| `aa2_sub12_s` (12 m on S8/S9/S10) | 196 | 19,110 |
| `aa2_sub18_all` (18 m everywhere) | 272 | 36,856 |

These variants form the "number of baselines" axis.

## Averaging: no smearing

Channel width and integration are the largest whole multiples of the native
SKA-Low resolution (5.425 kHz, 0.849 s) whose bandwidth and time smearing each
stay below 1% amplitude loss (`observation.yaml`). The loss is evaluated for a
source at the station beam's half-power radius, on the longest baseline, at the
top of the band. The amplitude is sinc(x), with

- bandwidth: x = π Δν B θ / c
- time: x = π ω_E B θ Δt / λ

For AA2 (65 km) this gives about 10.85 kHz and 0.849 s. So sweeps are specified
as bandwidth and duration, and n_chan and n_time follow from them. The data
volumes are what a real smearing-limited AA2 averaging step would produce.

## Fairness

- **Same inputs.** Every tool reads the same staged MS and the same sky-model
  components. One catalogue is converted to OSKAR, BBS and hyperdrive formats.
  Each file holds exactly N components, and hyperdrive's veto is disabled so it
  doesn't drop any.
- **Same physics.** The beam models match one-to-one between hyperbeam/hyperdrive
  and EveryBeam. The beam cadence is matched: DP3 `beam_interval` against
  hyperdrive's knot spacing and per-timeblock evaluation. Solution interval,
  iteration limit and tolerances are shared.
- **Beam code control.** hyperdrive with `--beam-type everybeam` uses the same
  beam code as DP3. Comparing it with hyperdrive's native beam separates
  beam-implementation speed from predict/solve speed.
- **Same CPU budget.** CPU runs (on the CPU nodes) and GPU runs (on the GPU
  nodes) get the same number of cores (32); the GPU run adds one GPU. Nodes aren't
  allocated exclusively, so each run records the node's load average. Every row
  also records the CPU and GPU model, the cores and GPUs allocated, and the
  image's compiler flags (`/opt/sksgpu-build.json`).
- **Two speedups.** The wall-time speedup is CPU time / GPU time. The cost
  speedup compares allocation units, i.e. wall hours × (cores × 1 + GPUs × 6),
  using the cluster's billing weights (`cluster.billing_weights`). That's what
  each answer costs to compute. The pipeline projection reports both.
- **Optimised builds.** Each image is built natively on its own cluster
  (`-march=native`, `-C target-cpu=native`, ducc0 from source, CUDA arch from the
  node's GPU).
- **Timing.** Each run gets one untimed warm-up, then the median and IQR of 3+
  repeats. Wall time is the primary number. Tool-internal stage times (WSClean
  inversion/prediction, DP3 step breakdown, hyperdrive stages) are recorded as
  well, along with GPU utilisation, power and energy, and CPU package energy
  (RAPL) where readable.
- **I/O.** Datasets are staged from the shared disk (`storage.archive`) to
  node-local storage (`storage.fast`) before timing. A DP3 read-only pass on each dataset gives the I/O floor.
- **Correctness gates.** A run only counts if its output is right:
  - calibration: recovered gains vs the simulated truth (amplitude and phase,
    gauge-fixed to a reference station);
  - everything else: outputs exist and are non-empty.

  Runs that fail a gate are excluded from tables, fits and projections, and are
  listed in the report.

## Hyperbeam beam-performance parity (Phase 0b)

Dev's beam-evaluation performance improvements go into new branches on the forks:
hyperbeam `ska-port` → `ska-port-perf`, and hyperdrive `main` → `ska-beam-perf`.
They have to pass hyperbeam's EveryBeam reference tests for all three models.
Set `versions.hyperbeam_variant: both` and build the `hyperdrive-opt` images,
and the report then shows release and optimised numbers side by side.

## Scaling and projection

- Per-axis power laws, T ∝ x^b, along each one-at-a-time sweep. The slope b
  says how a tool scales with baselines, sources, channels and image size.
- A non-negative work model per (task, tool, device, beam), T = t0 + Σ c_k W_k:
  - calibrate/predict: W = {n_vis, n_vis·n_src}
  - gridding: W = {n_vis, N_pix² log N_pix}
- Projection: Σ repeats × T for the scenarios in `pipeline_projection.yaml`,
  using the fastest fitted tool per device. The station count is extrapolated
  to AA* and AA4 with baselines ∝ N². These are projections from fits; the report
  says so.

## The sky

The simulated sky comes from one of three sources (`skymodel.source`, or `--sky`):

- **`trecs`** (default): the public T-RECS simulation of star-forming galaxies
  and AGN (Bonaldi et al. 2019), downloaded with `sksgpu trecs fetch`. Fluxes
  are given at 150 MHz and above; each source's spectrum is the power law
  through its two lowest frequencies, extrapolated below 150 MHz. The
  published catalogues cover less area than a wide SKA-Low field (substations
  widen it to roughly 10-15 degrees at 100 MHz), so the patch is tiled over
  the field with random rotations and flips. Repeated sources matter for
  imaging, not for timing.
- **`catalogue`**: a source catalogue of your own, e.g. GLEAM-X. With
  `faint.enabled`, T-RECS adds
  the faint population under it, with limits found at run time:
  - the catalogue's completeness flux S_c is the turnover of its differential
    counts dN/dlogS over the field at `ref_freq_hz`; above S_c the sky is the
    catalogue, below it T-RECS, so nothing is counted twice;
  - the floor follows from the source budget (`selection.max_components_sim`):
    T-RECS sources are added brightest first until the sky holds that many.

  Both numbers are recorded in `skymodel_meta.json`. Calibration models stay
  the brightest N catalogue sources, as in practice: the faint flux is the
  unmodelled sky a real calibration faces.
- **`synthetic`**: random power-law sources, for offline tests only.

Runtime depends on how many components there are, not how bright they are,
so the parametric results hold for any of them. The faint layer makes the
data more realistic (unmodelled flux affects how many iterations calibration
needs) and gives the predict sweep a realistic top end.

### Catalogues you can't share

A catalogue doesn't have to be public to be used. `skymodel.py` reads only
the configured columns and logs only counts, flux totals and a SHA-256 of the
file, never its rows. The catalogue's path and column names can live in the
git-ignored `config/skymodel.local.yaml` and `.env`, and `.gitignore` blocks
catalogue and sky-model files. The results record the sky's statistics
(`skymodel_meta.json`), not its sources.
