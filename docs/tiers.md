# Tiers

A tier is a named set of problem sizes, defined in `config/sizes.yaml`. There
are three:

- **S**: the smoke test. A few tiny datasets; meant to check that everything
  runs, not to measure anything.
- **M**: the main benchmark.
- **L**: larger datasets, for the biggest points of the scaling curves.

Each tier has a reference point, and each task varies one parameter at a time
away from it (`sweeps`). Every dataset starts at 140 MHz
(`observation.yaml`). Channel width and integration time follow from the
array's longest baseline (see
[methodology](methodology.md#channel-width-and-integration-time)): 10.85 kHz
and 0.849 s for every AA2 variant.

`sksgpu plan --tier <S|M|L>` prints the runs and datasets a tier will create.

## Array variants

| Variant | Stations | Substations | Baselines |
|---|---|---|---|
| `smoke_nosub` | 5 (S8-1, S8-2, S9-1, N8-1, E8-1) | none | 10 |
| `smoke` | 11 | the 2 S8 stations each split into 4 × 18 m substations; 3 stations whole | 55 |
| `aa2` | 68 | none | 2,278 |
| `aa2_sub18_s` | 116 | the 16 S8/S9/S10 stations each split into 4 × 18 m substations; 52 whole | 6,670 |
| `aa2_sub12_s` | 196 | the 16 S8/S9/S10 stations each split into 9 × 12 m substations; 52 whole | 19,110 |
| `aa2_sub18_all` | 272 | all 68 stations each split into 4 × 18 m substations | 36,856 |

## S: smoke test

Reference: `smoke` array, 282 kHz bandwidth, 27.2 s, 10 sources, analytic beam,
256-pixel image, no noise, and the simulated sky is exactly the calibration model. 49 runs.

| Dataset | Array | Bandwidth | Channels | Duration | Timesteps | Size |
|---|---|---|---|---|---|---|
| `smoke_nosub_ch4_t4` | `smoke_nosub` | 282 kHz | 4 × 70.5 kHz | 27.2 s | 4 × 6.8 s | 17 kB |
| `smoke_ch4_t4` | `smoke` | 282 kHz | 4 × 70.5 kHz | 27.2 s | 4 × 6.8 s | 95 kB |

The smoke arrays are only 11 km across, so their channels and integrations are
much longer than AA2's.

Sweeps: every tool, device and beam model once: `eep-sph` on `smoke_nosub` (it
can't run on substations, see
[methodology](methodology.md#beam-models-and-substations)), the other beams on
both arrays. The data are noiseless and the simulated sky is the calibration
model, so calibrating with the simulation's beam (`analytic`) has to reproduce
the data to within 5% on the baselines above the shared 250λ uv-cut (every
inter-cluster baseline; see
[methodology](methodology.md#making-the-comparison-fair)); runs with other
beams record their errors without a pass/fail (the gains absorb the beam
difference). The beam benchmark uses 50 directions and
one repeat.

## M: main benchmark

Reference: `aa2_sub18_s`, 781 kHz bandwidth (one coarse channel), 120 s,
1,000 sources, analytic beam, 4096-pixel image at 2″. 258 runs, 8 datasets,
86 GB.

| Dataset | Array | Bandwidth | Channels | Duration | Timesteps | Visibilities | Size |
|---|---|---|---|---|---|---|---|
| `aa2_ch72_t141` | `aa2` | 781 kHz | 72 | 120 s | 141 | 2.3 × 10⁷ | 1.6 GB |
| `aa2_sub18_s_ch72_t141` (reference) | `aa2_sub18_s` | 781 kHz | 72 | 120 s | 141 | 6.8 × 10⁷ | 4.8 GB |
| `aa2_sub12_s_ch72_t141` | `aa2_sub12_s` | 781 kHz | 72 | 120 s | 141 | 1.9 × 10⁸ | 13.6 GB |
| `aa2_sub18_all_ch72_t141` | `aa2_sub18_all` | 781 kHz | 72 | 120 s | 141 | 3.7 × 10⁸ | 26.3 GB |
| `aa2_sub18_s_ch18_t141` | `aa2_sub18_s` | 195 kHz | 18 | 120 s | 141 | 1.7 × 10⁷ | 1.3 GB |
| `aa2_sub18_s_ch288_t141` | `aa2_sub18_s` | 3.125 MHz | 288 | 120 s | 141 | 2.7 × 10⁸ | 18.6 GB |
| `aa2_sub18_s_ch72_t35` | `aa2_sub18_s` | 781 kHz | 72 | 30 s | 35 | 1.7 × 10⁷ | 1.2 GB |
| `aa2_sub18_s_ch72_t565` | `aa2_sub18_s` | 781 kHz | 72 | 480 s | 565 | 2.7 × 10⁸ | 19.1 GB |

Other sweeps, on the reference dataset:

- calibration: 100 to 10,000 sources, all four beam models (`eep-sph` on `aa2`);
- predict: 100 to 30,000 sources, all four beam models (`eep-sph` on `aa2`);
- beam evaluation: 10³ to 10⁵ directions;
- imaging: image sizes 1024 to 8192 pixels, pixel scales 1″, 2″ and 8″;
- gridding kernels: accuracy 10⁻³ to 10⁻⁵.

## L: large datasets

Reference: as M, but 3.125 MHz bandwidth, 480 s, 10,000 sources and an
8192-pixel image. 139 runs, 4 datasets, 724 GB.

| Dataset | Array | Bandwidth | Channels | Duration | Timesteps | Visibilities | Size |
|---|---|---|---|---|---|---|---|
| `aa2_ch288_t565` | `aa2` | 3.125 MHz | 288 | 480 s | 565 | 3.7 × 10⁸ | 25 GB |
| `aa2_sub18_s_ch288_t565` | `aa2_sub18_s` | 3.125 MHz | 288 | 480 s | 565 | 1.1 × 10⁹ | 74 GB |
| `aa2_sub12_s_ch288_t565` | `aa2_sub12_s` | 3.125 MHz | 288 | 480 s | 565 | 3.1 × 10⁹ | 213 GB |
| `aa2_sub18_all_ch288_t565` | `aa2_sub18_all` | 3.125 MHz | 288 | 480 s | 565 | 6.0 × 10⁹ | 411 GB |

Sweeps: calibration with 1,000 to 30,000 sources; imaging up to 32768 pixels
(a full station's field out to the first null is about 15k pixels at 2″, and
the substations' wider fields need about 25–40k); a-term imaging (IDG with the
beam) up to 32768 pixels and across the arrays; and a clean (5 major cycles)
up to 16384 pixels and across the arrays. The last two are where IDG's GPU
kernels should pay off: more work per visibility, and fixed costs spread over
many gridding passes. The largest dataset may not fit on a node's local disk; check
`storage.fast_quota_gb`, or set `storage.stage: false` to read it from the
shared disk.

## Changing a tier

Edit `config/sizes.yaml`: change the reference point, add values to a sweep,
or add a tier of your own. `sksgpu plan` shows the result before anything is
simulated.
