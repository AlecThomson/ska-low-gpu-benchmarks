# What the first smoke test must confirm

These are assumptions the code makes that can't be checked without the real
tools. Each one is a config switch or a small fix. Run `sksgpu smoke`, then go
through this list against the logs in `$SKSGPU_DATA/sksgpu/results/S/logs/<run_id>/`.

| # | Assumption | Where | If wrong |
|---|---|---|---|
| 1 | OSKAR writes `PHASED_ARRAY`, and `check-ms --fix` makes ELEMENT_OFFSET match the true layout | `simulate.check_ms` | The `.check.json` next to each dataset says what's off |
| 2 | OSKAR feed angle = +station rotation (matches COORDINATE_AXES) | `telescope.oskar_feed_angle_deg` | `axis_angle_err_deg_max` in the check report. Flip the sign |
| 3 | DP3 beam keys: `usebeammodel`, `beammode`, `elementmodel=<EveryBeam name>`, and how DP3/WSClean find the `skalow` and EEP-grid coefficient files | `tasks/calibrate.py`, `tasks/predict.py` | Add keys or env via `tools.yaml: dp3_beam_args` |
| 4 | hyperdrive reads OSKAR MSs with the right pol/UVW convention | calibrate gains gate | `tools.yaml: hyperdrive_extra_args: ["--convention", "oskar"]` |
| 5 | WSClean `-grid-with-beam -beam-model <name>` works for the OSKAR/SKA-Low telescope | `tasks/imaging.py` | Adjust names in `beam_models` |
| 6 | ska-sdp-func exposes `grid_data.GridderUvwEsFft` and builds with CUDA from pip | `kernels.py`, `containers/python/Dockerfile` | Fix the import, or the build `CMAKE_ARGS` |
| 7 | hyperdrive/OSKAR log lines give useful stage timings | `parsers.py` | Add the captured logs to `tests/fixtures/` and tighten the parsers |
| 8 | Gains gate thresholds (5% amplitude, 5° phase) suit the sky truncation and noise | `tasks/calibrate.py` | Tune `max_amp_err` / `max_phase_err_deg` |
| 9 | The GitHub Actions container builds fit in the runners' disk and 6 h limit (astron is the biggest) | `.github/workflows/containers.yml` | Split the image's stages over more jobs, or build it with `docker buildx bake` on a machine with Docker |
| 10 | `sksgpu trecs fetch` downloads one tier (default `wide`) and prepares `prepared_<tier>.fits`; the columns match the reader (`I<MHz>` fluxes in mJy, `xcoord`/`ycoord`, `Size`, `e1`/`e2`) | `trecs.py`, `skymodel.yaml` `trecs` | Pass `--url` (a mirror or a local copy) or `--tier`; map names in `trecs.columns` (`fetch --list` prints them); `trecs prepare` redoes the compaction |
| 11 | The T-RECS patch tiles sensibly over the field: `skymodel_meta.json` has the patch side and component count you expect | `trecs.place` | Set `trecs.patch_side_deg`, or run the T-RECS code for a larger area |
| 12 | With `faint.enabled`, the estimated completeness flux is plausible for the catalogue | `skymodel.completeness_flux` | Set `faint.completeness_jy` |

## Known approximations (documented, timing unaffected)

- **EEP indices.** `eep-sph` uses per-element patterns. Substation elements are
  a subset of their parent station, and the tools index EEPs by element
  position in `PHASED_ARRAY`. The true ska-low-tmdata EEP ids are recorded in
  `<variant>.stations.json` if a tool needs them later.
- **One station size.** `ska_benchmark.py` times one 256-element station.
  Substations have 25 to 67 elements. The per-element cost is the transferable
  number, and hyperdrive/DP3 calibration timings include the real substation beams.
- **No curvature in OSKAR.** OSKAR's sky format has no spectral curvature, so
  the simulated sky uses the local spectral index. The calibration and predict
  models keep the curvature.
- **CPU predict in DP3 GPU runs.** DP3's GPU run puts only the solver on the
  GPU; predict and beam stay on the CPU. That is the tool as it is, so it's
  reported as such.
- **Different host CPUs.** The CPU nodes' CPUs and the GPU nodes' host CPUs
  may differ. The report lists both, and the "CPU" column always means the
  CPU-node run.
