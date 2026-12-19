# Running record: feature/real-simul

Date: 2026-12-19. Repository: `matthewpeterkort/PhysiCell`, branch
`feature/real-simul`, checkout `c4ae2aa` (branch had not advanced).
Human-reviewable calibration summary: [feature-map.md](feature-map.md).
Metabolism build-out roadmap: [metabolism-goal.md](metabolism-goal.md); oxygen
adaptation subgoal: [adaptation-goal.md](adaptation-goal.md). The pinned
`modern-cpp` and `nsight-port-cpu-to-gpu` submodules were initialized and read
for future C++/Kokkos promotions. Outputs referenced here are under gitignored
`output/` unless noted.

## Hardware and checkout audit

- 4 x NVIDIA H200 NVL (143,771 MiB each, compute capability 9.0), driver 610.43.02,
  CUDA toolkit 13.0.2 (nvcc 13.0.88), Kokkos 5.3.1.
- Visibility: all four devices visible (no `CUDA_VISIBLE_DEVICES` restriction at start).
  Topology: all GPU pairs NV6; NUMA group 0 = GPUs 0-1, group 1 = GPUs 2-3.
- Shared nodes were busy at start: GPU utilization 99-100%; free memory GPU0 4.5 GiB,
  GPU1 22.9 GiB, GPU2/3 ~28.9 GiB. Single-GPU smoke tests used GPU1
  (`CUDA_VISIBLE_DEVICES=1`).
- FP32, 32-bit slots, extension set default (includes glioblastoma).
- CUDA build flags:
  `KOKKOS_ARCH=HOPPER90 NVCC_FLAGS="-O3 -std=c++20 -arch=sm_90"`.
  Python extension adds `CXXFLAGS="-O3 -march=native -std=c++20 -fPIC"` and
  `NVCC_FLAGS="... -Xcompiler=-fPIC"`.
- Fresh build: CLI 80 s (Kokkos clone/build included), native Python extension 50 s.
  Artifacts reused: `project_gpu`, `build/fp32/python/_native.so`. Slice 3 incremental
  rebuild: 4 s CLI, 3 s Python extension.
- Local import shim for Python smoke tests:
  `build/fp32/python/physicell_cuda/_native.so -> ../_native.so` with
  `PYTHONPATH=python:.:build/fp32/python` and `PHYSICELL_BACKEND=cuda`.

### Single-H200 smoke tests

- `./project_gpu --validate examples/metabolism/model.yaml` passed.
- CLI metabolism example (`--snapshots on`, `PHYSICELL_REPORT_PHASE_TIMES=1`): exit 0,
  simulated 60 min, 1 cell. Startup `cuda_field` 2.159 s, `resident_start` 2.209 s;
  simulation wall 0.0501 s; snapshot capture 0.00213 s, queue wait 0.00229 s,
  final drain 0.00161 s; glucose 0.88326 mM, oxygen 0.086808 mM.
- Native Python entry (`Model.from_yaml(...).simulate`): metabolism sim wall 0.0485 s,
  total 3.915 s including cold CUDA/Kokkos initialization, glucose 0.88326 mM,
  oxygen 0.086808 mM. Coupled tissue (`examples.tumor_biology.model.tissue()`):
  sim wall 0.0104 s, total 0.0264 s, simulation time 1 min, 4 cells, all founder 0 and
  generation 2, oxygen 0.2 mM.
- Existing GPU tests targeted on one H200: `8 passed in 33.78 s`
  (`test_metabolism.py::test_experiment_and_restart`,
  `::test_glycolysis_switch_and_restart`,
  `test_tumor_biology.py::test_combined_tissue_restarts_and_preserves_ancestry`,
  `test_python_bindings.py::TestPythonBindings::test_glucose_lactate_exchange`,
  `::test_coupled_tissue_model`, compact/legacy variants included).
- Commands/logs: `output/real-simul/build-cli.log`, `build-python.log`,
  `smoke-metabolism-cli.log`, `smoke-python.log`, `smoke-pytest.log`.

## Audit of the six implementations against their plans

| Plan | Implemented and checked | Gaps / caveats |
| --- | --- | --- |
| 1. Metabolism | Typed `Metabolism`/`MichaelisMenten`/`Glycolysis`, YAML validation, packed per-substrate columns, shared voxel demand, realized rates in rules/snapshots, restart/death/division/insertion tests, HCT116 examples. | Membrane transport, explicit intracellular energy/carbon pools, acidity remain open per plan. HCT116 low-supply and late-lactate mismatches unresolved. |
| 2. Growth regulation | `GrowthControl` nutrient (concentration/uptake) and pressure gates multiply the single stochastic exit rate of the first live phase; reversible via existing cycle; rules writer conflict rejected; supply/pressure switch tests. | No spheroid phase-profile vs marker or compression/release validation yet. Fixed-duration exit rejected rather than paused. |
| 3. Adaptation | One bounded `hypoxia_memory` per cell; exact exponential induction/recovery per transport interval; boundary schedule; snapshot and rule input; initial value, division copy, relocation, death stop, type-change reset; restart test across switch. | Boundary cursor is not stored in checkpoints (replay of passed entries is currently idempotent because entries are sorted and reapplied in order). Fusion policy and pulse/zero-length/interval-refinement acceptance tests not added. Murphy switches not yet fit. |
| 4. Clonal evolution | `track_lineage`, 64-bit IDs, founder/parent/generation per cell, lineage CSV events, division and loss/ingestion handling, restart; exact lineage arrays in both snapshot layouts. | Only division/loss event kinds; death onset vs removal and type-change events are not distinct; no Python founder/descendant/clone query helpers; no mutation or multi-GPU ordering acceptance test; buffer overflow is detected at drain rather than before drop. |
| 5. Extracellular matrix | `FiberMatrix` CSV with mesh-center validation, alignment [0,1], isotropic default, 2D planar check; `ContactGuidance` blends velocity toward unoriented axis preserving speed; zero strength no-op. | Guidance is applied only when motility redraws (not every mechanics step for persistent cells); limited tests (only coupled example check); no density/resistance/remodeling (deferred by plan). |
| 6. Vascularization | `PerfusedVessels`/`VesselExchange` CSV validation, segment surface area mapped to crossed voxels, duplicate IDs/overlap with fixed faces rejected, bounded bidirectional exchange before cell uptake, exact washout balance test. | Net transferred amount is not recorded as a separate output; no reversed-gradient/overlap/bifurcation/restart or analytical cylinder acceptance suite; pressure network and growth/regression deferred by plan. |

## Slice 1: HCT116 glucose and lactate mismatch

- Standalone and native comparisons run from the committed example:
  `python examples/metabolism/exchange.py` and
  `python examples/metabolism/exchange.py --simulate --output output/real-simul/slice1/exchange-native.csv`.
  Fresh native run on H200 GPU1, exit 0, 5 s total.
- Native agrees with the standalone integrated equation: normoxia/hypoxia
  glucose and lactate rates match `302.20/498.60` and `752.40/1416.00` fmol/cell/h
  within `1e-5` relative tolerance; 11-day forecast frames agree to `<=1.3e-4 mM`
  (FP32 rounding, tolerance 0.001 mM). Exact native/standalone values are in
  `output/real-simul/slice1/exchange-native.log` and `exchange-*.csv`.
- Agreement with equations is not agreement with experiment: Blondeel observed
  glucose/lactate at days 2/4/6/11 vs forecast: native glucose `19.350, 13.359,
  7.389, ~0` vs observed `19.35, 16.775, 16.525, 13.85` mM; native lactate
  `3.648, 5.194, 6.734, 8.640` vs observed `2.775, 4.525, 7.875, 20.125` mM.
  The failed forecast is preserved in the committed example and CSV outputs.
- Late-interval carbon balance (days 4-11, plotted means): glucose falls
  2.925 mM, lactate rises 15.60 mM; at fixed volume at most `2 x 2.925 = 5.85 mM`
  lactate can come from concurrent glucose, excess `9.75 mM` (late yield 5.333
  lactate/glucose). Whole 0-11 interval yield is 1.567, and early 0-4 glucose loss
  (8.575 mM) allows 17.15 mM lactate while only 2.425 mM appeared, leaving up to
  14.725 mM potentially deferred.
- What distinguishes candidate explanations:
  - Assay volume/evaporation: water loss alone cannot supply carbon; at maximum
    yield 2 the plotted means require `>=20.4%` water loss; with Tidwell 2D yield
    0.258 they require 62.6%, with Grassian 21% yield 1.650 about 25.1%. Needs
    measured well volumes and cell-free evaporation controls.
  - Delayed release: deferred early lactate (up to 14.725 mM from early glucose)
    could cover the late excess; needs frequent sampling/medium exchange or
    intracellular pool measurements. Endpoint concentrations cannot identify it.
  - Other substrates/exchange: glutamine/amino-acid carbon, lactate uptake or
    lysis can change net extracellular lactate; needs parallel `13C` glucose/
    glutamine tracing, viability/biomass and cell-free controls.
- Scope: human HCT116 cell culture; the example's volume/cell count and serial
  5 uL sampling assumptions are assay-specific and not patient-level claims.
- Membrane prototype (`examples/metabolism/membrane.py`, `tests/test_membrane.py`):
  direct five-point curve reproduces the documented four-hour check
  (0.10/0.50/1.32 -> 0.00037/0.06798/0.75571 mM). Adding a 1.2 pL intracellular
  compartment and reversible linear exchange, fitting 0.50/1.32 mM with
  `Km=0.092 mM` fixed, gives `max=5.332 fmol/cell/min`, membrane rate 7.85/min,
  and predicts 0.04026 mM at 0.10 mM vs ~0.07 observed (residual -0.0297 mM).
  Membrane resistance helps but does not resolve the low-supply mismatch; no C++
  state was justified. Assay geometry/volume and original replicate trajectories
  remain the next inputs.

## Slice 2: WM983b melanoma spheroid benchmark

- Source: Murphy et al., PLoS Comput Biol 19(1): e1010833 (2023), DOI
  `10.1371/journal.pcbi.1010833`; data repository
  `https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation`, commit
  `4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4`. Assay: FUCCI-transduced human
  metastatic melanoma WM983b, 5000 cells/well in 96-well agarose-coated plates,
  Tu4% medium 200 uL/well, 50% medium replaced days 3 and 7; endpoint equatorial
  confocal sections days 2,3,4,6,8; normoxia 21% O2, hypoxia 2% O2.
- Normalized extracted data: `examples/tumor_biology/melanoma_measurements.csv`
  (511 rows from all three published workbooks; primary split uses WM983).
- Frozen before fitting (`output/tumor-biology/melanoma/freeze.json`,
  script `examples/tumor_biology/melanoma_benchmark.py`):
  - Calibration: WM983 normoxia, 57 spheroids (conditions 17/18/19/15/16).
  - Held out: WM983 hypoxia, 28 spheroids (conditions 1/2/3/4).
  - Reserved for adaptation only: WM983 deoxygenation (54), and WM793/WM164
    reoxygenation day-2/day-4 scenarios (67/46 and 47/43), 257 rows.
  - Readouts: `outer`, `inhibited` (20% cycling boundary), `necrotic`, `hypoxic`
    (pimonidazole, threshold 1.32% O2); zero means measured absence; missing
    values excluded pairwise (one missing PIM value in deoxygenation day 8).
  - Weights: equal per non-missing spheroid within a readout, equal readout weight
    in aggregate loss; no reactive outlier removal (published plots/MCMC used
    IQR outlier removal).
  - Acceptable errors: per-readout RMSE <= calibration median within-day
    biological SD: outer 9.32, inhibited 19.92, necrotic 14.36, hypoxic 14.35 um.
  - Initial condition: measured condition-specific day-2 mean outer radius
    (normoxia 214.53 um, hypoxia 178.03 um). Baseline comparison: homogeneous
    exponential outer growth `Ro=Ro0*exp(s_h t/3)`, inner readouts predicted 0.
  - Transfer assumption frozen: fixed oxygen consumption and waste parameters;
    hypoxia `Rc` scales as `sqrt(2/21)`, `Rd`, `s`, `lambda` fixed.
- Fit and held-out result (`results.json`, 7 s):
  - Spatial parameters: `s=0.21139/day`, `lambda=0.08317/day`, `Rc=233.37 um`,
    `Rd=226.64 um`; homogeneous `s_h=0.17716/day`; transferred `Rc_h=72.02 um`.
  - Calibration spatial RMSE (um): outer 13.19, inhibited 34.62, necrotic 29.03,
    hypoxic 25.24 (weighted aggregate 26.70). Homogeneous aggregate 90.93
    (outer 13.41). Spatial/tested model did not meet the frozen SD tolerance on
    any readout in calibration or held out; all acceptance booleans false.
  - Held-out hypoxia spatial RMSE (um): outer 40.03, inhibited 149.87, necrotic
    59.57, hypoxic 25.32 (aggregate 84.04). Homogeneous aggregate 128.70.
    Bootstrap 95% CI across biological replicates (2000 draws, stratified by day):
    outer [37.14,42.84], inhibited [145.79,153.54], necrotic [53.73,69.06],
    hypoxic [20.88,29.93].
  - Mechanistic reading: normoxia-fitted oxygen consumption predicts immediate
    necrosis in 2% O2 (132 um at day 2 vs observed 0) and no inhibited region
    (`Rd > Rc_h`), while observed hypoxia grows from 178 to 229 um with large
    inhibited/necrotic regions. Avoiding day-2 necrosis would require roughly
    `alpha_h/alpha_n <= 0.164` under this geometry. This discrepancy is measured;
    matching it requires an oxygen-dependent/adaptive uptake mechanism or a
    changed growth-inhibition mechanism, not a refit hidden inside held-out data.
- Tests added: `tests/test_melanoma_benchmark.py` (3 passed in 0.18 s).

### Adaptation switch check (separate WM793b split)

- Frozen manifest v2 `output/tumor-biology/melanoma-adaptation/freeze.json`
  (`examples/tumor_biology/melanoma_adaptation.py`): baseline constant WM793b
  normoxia + hypoxia (93 spheroids) fit the two endpoint parameter sets;
  reoxygenation day-2 post-switch rows (55) fit one recovery time; reoxygenation
  day-4 post-switch rows (23, days 6 and 8) held out. This is a new WM793b
  experiment; WM983b benchmark was not changed.
- Baseline audit found that multi-start fitting still prefers `Rc > Ro` for
  constant WM793b hypoxia (predicting no necrosis) because some pimonidazole
  radii are smaller than the necrotic core. Murphy et al. Fig BB(c) excludes
  images where pimonidazole does not surround the necrotic core, so v2 masks
  `hypoxic` only when `PIMOuterRadius < NecroticRadius` (53 rows overall;
  WM793b hypoxia 7, training switch 1, held-out switch 2). v1 manifest/results
  are preserved as `freeze-v1.json` / `results-v1.json`.
- Endpoint fits (multi-start): normoxia `s=0.2518/day`, `lambda=4.69/day`,
  `Rc=269.1 um`, `Rd=243.1 um`; hypoxia `s=0.0548/day`, `lambda=0.375/day`,
  `Rc=302.0 um`, `Rd=157.1 um` (constant hypoxia still trades off necrotic
  core against hypoxic radius); `alpha_h/alpha_n=0.0756`. Single-memory recovery
  time `tau=1.98 days`.
- Training (day-2 switch) RMSE um: outer 16.61, inhibited 44.92, necrotic 11.63,
  hypoxic 16.16 (aggregate 25.93). Held-out (day-4 switch) RMSE: outer 12.05,
  inhibited 32.66, necrotic 10.96, hypoxic 15.36 (aggregate 19.80). Frozen
  tolerances (outer 10.88, inhibited 16.85, necrotic 8.27, hypoxic 10.50 um):
  none pass. One timescale transfers between switch days (held-out aggregate
  even improves over training), but a single memory variable misses structural
  recovery; next test separate core-clearance/proliferation timescales after
  checking mechanics/clearance.
- WM983b baseline fit was rerun with the same multi-start optimizer; frozen
  results are unchanged (calibration aggregate 26.70, held-out 84.04 um).
- Timescale comparison on the same frozen WM793b split: single memory held-out
  aggregate 19.80 um; two timescales (oxygen+waste 1.83 d, growth+death 2.81 d)
  train 22.98 / held-out 23.67 um; four timescales (Rc 0.074 d, Rd 1.92 d,
  s 3.22 d, lambda 20 d) train 21.43 / held-out 23.97 um. Additional timescales
  improve training but not held-out structure; no extra state is justified
  before a fresh switch and core-clearance/mechanics check.
- Dynamic necrotic-core candidate (separate Rn state relaxing to oxygen equilibrium
  with growth/clearance rates) tested on WM793b constant hypoxia: best fit still
  chose `Rc > Ro` (predicted necrotic radius 0, necrotic RMSE 51 um); forcing
  `Rc` near/below `Ro` with slow core growth raised aggregate loss (e.g. `Rc=190`
  necrotic RMSE 24 um but hypoxic RMSE 70 um). Core dynamics alone did not resolve
  the endpoint tradeoff, so no new core state was promoted; v2 frozen results
  remain authoritative.
- Fresh untouched WM793b deoxygenation prediction (post-switch days 3,4,6,8;
  hypoxic readout masked per Murphy rule) using the frozen recovery time as the
  induction time fails: aggregate RMSE 103.99 um (outer 82.77, inhibited 155.03,
  necrotic 74.40, hypoxic 82.70); predicted day-3 outer collapses to 116.4 um
  (observed 198.7), inhibited stays 0, and growth never recovers. The immediate
  2% O2 step with normoxic consumption predicts a large core before memory can
  change uptake; induction and recovery clearly need separate times and a new
  fresh validation after refitting. Fitting a separate induction time on that
  deoxygenation protocol (now development data) hits the lower bound
  `tau_ind=0.0132 d`, improving aggregate RMSE to 65.08 um (outer 22.50,
  inhibited 53.72, necrotic 82.36, hypoxic 82.26), but constant-hypoxia
  endpoints still predict zero necrosis and underpredicted inhibited/hypoxic
  radii; structural model/endpoint work is still needed before engine changes.
- Membrane prototype and fresh-switch records added; `tests/test_membrane.py`
  runs when SciPy is available and is skipped otherwise; combined unit checks
  pass.
- Lactate lever evidence audit: existing primary HCT116 comparisons remain
  Grassian, Gaglio, Saoub, Tidwell, Blondeel and Schmid; no quantitative human
  HCT116/melanoma lactate-uptake/import series was found in the first targeted
  search, so import/exchange kinetics are marked data-blocked rather than fitted
  to endpoints.
- Glutamine lever evidence: Gaglio 2020 (`10.1186/s40170-020-00227-4`)
  Additional file 2 (`MOESM2.xlsx`) contains an untreated human HCT116 13C-MFA
  flux map. Extracted to `examples/metabolism/gaglio_2020_fluxes.csv` and
  summarized by `examples/metabolism/glutamine.py`: glucose uptake 0.5239,
  lactate export 1.0348 (Lac/Glc 1.9752), glutamine uptake 0.255,
  glutaminolysis 0.2491 (97.69% of GLN), glutamate export 0.0418 (16.39% of GLN),
  biomass glutamine ~2.3% of uptake. The workbook does not state absolute flux
  units, so only dimensionless ratios are accepted for now and no absolute rate
  or engine change is promoted. Frezza 2011 (`10.1371/journal.pone.0024411`,
  PMC3166325) gives HCT116 chronic 1% O2 profiling (respiration reduced, oxygen
  consumption cited as ~50% of normoxic by Fan 2013) and motivates oxygen
  adaptation plus autophagy/amino-acid/fatty-acid catabolism; no tabular HCT116
  glutamine exchange rates there. `tests/test_glutamine.py`: 2 passed in 0.01 s.
- No engine change was justified by these searches; next glutamine step is to
  confirm flux units and find a second untreated HCT116 condition before fitting
  uptake/conversion parameters.
- Implemented generic substrate-to-product conversion in the engine:
  `Conversion(substrate, product, yield_per_uptake, hypoxic_yield_per_uptake)`
  in typed Python, YAML `metabolism.conversions` validation, shared Kokkos
  release kernel (`product_release`), rule signals, and snapshot/checkpoint
  columns. Product release follows realized substrate uptake; optional hypoxic
  yield requires `adaptation` and is linearly interpolated with existing
  `hypoxia_memory`; duplicate product per cell type including glycolysis is
  rejected. No new state; existing defaults/checkpoint layouts unchanged.
  Incremental rebuild: CLI 43 s, Python extension 45 s. Verification on H200
  GPU1: conversion typed/validation/GPU/restart tests + glycolysis regression
  `13 passed in 6.03 s`; followed by existing lactate/hypoxic/validation tests
  `14 passed in 3.43 s`. `docs/settings-reference.md` updated.
- Glutamine units/second condition: Hao et al. 2016 (`10.1038/ncomms11971`,
  PMC4915131) Fig. 7a reports untreated HCT116 isogenic PIK3CA WT vs mutant
  glutamine consumption (2 mM [U-13C5]Gln, 1e6 cells, 24 h, GC-MS leftover
  medium). Axis OCR confirms units `nmol/h per million cells` (= fmol/cell/h);
  digitized bar means WT ~76.8, mutant ~97.4 fmol/cell/h (ration 1.268).
  Parental HCT116 carries PIK3CA H1047R, so the mutant clone matches the
  parental genotype. Added `examples/metabolism/hao_2016_hct116_glutamine.csv`
  and script support; `tests/test_glutamine.py`: 3 passed in 0.01 s. Gaglio
  2020 absolute units remain unstated in MOESM2, so its ratios are accepted but
  no absolute parameter is inferred from that workbook. Only one Hao
  concentration (2 mM) is available, so max_rate and half_saturation remain
  unidentifiable; a concentration series is the next required experiment.
- HCT116 1a geometry/sampling: fetched Mao 2018 Methods/S1 (`PMC6218095`,
  PMID 30356233). Protocol recovered: 95,000 HCT116/well, 0.2 mL glucose-free
  medium without FCS, 20% O2, eight glucose starts (0.10-1.77 mM), serial 5 uL
  samples at 1, 2, 4 h, four replicates, means+/-SD. S1 0.2 mL coarse grid uses
  NZB=40 layers of 164 um -> 6.56 mm depth, 30.49 mm2 area, 5 uL/layer. Added
  `examples/metabolism/mao_2018_layered.py` + tests (`5 passed in 3.70 s`).
  Bulk depth-averaged readings reproduce 0.50/1.32 mM endpoints with published
  parameters (0.2226/0.7796 vs 0.22/0.80); top-layer readings over-predict
  (0.332/1.039). Layered direct fit Vmax=4.972, Km=0.0698; membrane fit low
  prediction 0.0426, direct 0.0404, both still below digitized low-supply
  0.0687+/-0.0025 (~11 SD), so no transport state promoted. Missing: original
  replicate trajectories, plate brand/lateral area, meniscus/evaporation and
  sampling depth/mixing.
- 1c/4 lactate and pH evidence: Barnes et al. 2020 Br J Cancer
  (`10.1038/s41416-020-0777-y`, PMC7188671, PMID 32152504), 24 h 12-well
  HCT116 cultures (1e5/well, DMEM 5.6 mM glucose/2 mM glutamine/10% FBS) with
  0/10 mM lactic acid and 1H NMR rates in fmol/cell/h. Digitized Fig. 3a-b
  bars/caps (n=3 SEM): untreated 506+/-30 glucose uptake, 996+/-58 lactate
  release (ratio 1.97; Gaglio control 1.975; Grassian 21% 1.65 predicts 835 vs
  996); 10 mM lactic acid pH 6.8 gives 410+/-45/1027+/-58 net release with
  13C3-lactate entering pyruvate M+3/citrate M+2 and HCl pH 6.5/sodium-lactate
  controls. Added `examples/metabolism/barnes_2020_hct116_rates.csv`, exchange
  comparisons + test (`2 passed, 47 deselected in 0.12 s`). Absolute lactate
  import flux and paired pH/buffer titration remain unavailable; no engine
  import state promoted, Blondeel late failure unchanged.
- 1e fatty-acid evidence: assembled four primary human HCT116 studies and added
  `examples/metabolism/fatty_acid_evidence.csv`, `fatty_acids.py`,
  `tests/test_fatty_acids.py` (`1 passed in 0.01 s`). Lin 2024 (PMC11016156,
  DOI 10.1016/j.aca.2024.342511) reports >90% depletion of 100 uM
  BSA-[U-13C16]palmitate over 24 h in HCT116, mostly esterified into complex
  lipids with desaturation and minor beta-oxidation scramble; Itzenhäuser 2026
  (DOI 10.1111/jcmm.71393) and Giudetti 2026 (DOI 10.1016/j.mcpro.2026.101554)
  report oleate/palmitate lipid-droplet and survival responses; Zaytseva 2015
  (DOI 10.18632/oncotarget.3783) reports FASN/etomoxir-dependent OCR/FAO and
  unchanged fluorescent palmitate uptake. No absolute per-cell uptake/oxidation
  flux with medium volume/cell count/time; no fatty-acid parameters fitted or
  promoted to engine.
- 4 acidity/pH evidence: assembled four primary HCT116-based studies and added
  `examples/metabolism/acidity_evidence.csv`, `acidity.py`,
  `tests/test_acidity.py` (`2 passed in 0.01 s`). Swietach 2009
  (DOI 10.1074/jbc.M109.006478) HCT116 spheroid core pHi ~6.3/pHe~6.9 (EV)
  vs pHi~6.6/pHe~6.6 (CA9); Hulikova 2011 (DOI 10.1074/jbc.M111.219899)
  HCT116 cell radius 6.55+/-0.14 um, pHi gradients 0.175+/-0.049 (CO2/HCO3),
  0.243+/-0.059 (+DIDS), 0.089+/-0.067 (+DMA), 0.243+/-0.044 (40 mM Hepes),
  0.314+/-0.079 (1 mM Hepes), mobile buffer ~30 mM Hepes equivalent, H+ flux
  range across five lines 0.7-7.0 mM/min at pHi 6.7; Lee 2018
  (DOI 10.1038/s41416-018-0216-5) HCT116 xenograft pHe 6.71 CA9 vs 6.86 EV,
  pHi 7.00 vs 6.99, lactate 10.01 vs 6.6 umol/g; Barnes 2020 medium pH 6.8 at
  10 mM lactic acid. Script checks beta_carb=10.1 mM/pH at 22 mM HCO3-, pHe7.4,
  pHi6.7. No paired time-resolved pH/lactate with known medium buffer
  composition/titration; no pH field/acid load promoted.
- 1c frozen lactate-yield benchmark: added
  `examples/metabolism/lactate_benchmark.py` + `tests/test_lactate_benchmark.py`
  (`1 passed in 0.01 s`). Calibration Grassian 21% O2 (302.2/498.6 fmol/cell/h)
  fits yield 1.650; held-out Barnes untreated HCT116 (506+/-30 Glc uptake,
  996+/-58 lactate release) predicts 834.85, residual -160.75, propagated/combined
  SEM 75.78, 2-SEM tolerance151.55, z=-2.12 → FAIL preserved; reserved Gaglio
  ratio1.975 predicts999.44 (residual+3.84). Manifest/results at
  `output/tumor-biology/lactate/{freeze,results}.json`; no engine change.
- 2b respiration/ATP evidence: added
  `examples/metabolism/respiration_evidence.csv`, `respiration.py`,
  `tests/test_respiration.py` (`2 passed in 0.01 s`). Mao HCT116 O2 max
  6.35+/-0.42e-17 mol/cell/s =228.6 fmol/cell/h. Barnes 506 glucose/995.6 lactate
  gives 98.4% glucose carbon to lactate, residual glucose oxidation demand 49.2
  O2 vs 228.6, gap179.4 (78%); Grassian 21% residual glucose needs317.4>228.6 O2.
  Frezza hypoxia glucose/lactate increase with partially preserved respiration;
  Russell ECAR is acidification not lactate-specific; Gaglio OCR/ATP assays lack
  absolute per-cell ATP pool. No ATP/P/O parameter fitted or promoted; engine
  unchanged.
- 2c biosynthesis/growth-demand evidence: added
  `examples/metabolism/biomass_evidence.csv`, `biomass.py`,
  `tests/test_biomass.py` (`2 passed in 0.01 s`). Gaglio 2020 HCT116 control
  biomass reaction (15 components, flux0.00012153 bounds0-0.00075465 arbitrary
  units) gives point biomass fractions of measured uptake: GLN2.3%, ARG32.0%,
  ASN13.0%, CYS42.6%, ILE100.1%, LEU30.2%, SER66.4% (wide intervals; reaction
  lacks complex lipids/nucleotides). Moscardó García 2021 shows biomass
  formulation changes HCT116 growth predictions; Mao 2018 doubling ~19h
  monolayer/22h spheroid; Shestov 2014 HCT116 glucose uptake ~100 fmol/cell/h at
  750 uM. No measured HCT116 macromolecular composition; no growth-coupled
  biomass sink/rate fitted or promoted; engine unchanged.
- 3a/3b storage/turnover + death-lysis evidence: added
  `examples/metabolism/turnover_evidence.csv`, `turnover.py`,
  `tests/test_turnover.py` (`1 passed in 0.01 s`). Lin 2014 HCT116 Bax-ko
  autophagy MRS (relative intracellular lactate/excretion reduction; necrosis
  vehicle1.5+/-0.1%, 24h starved3.0+/-0.4%, PI-103 4.6/6.6%; engineered/treated);
  Mao 2018 anoxia tag<0.15uM O2 24h +24h cytolysis delay and spheroid necrosis
  day5 with no lysis metabolites; Blondeel days4-11 lactate gain15.60 vs5.85 mM
  glucose-only ceiling (excess9.75; >=20.4% water loss alone); Lee 2018 static
  xenograft lactate10.01 vs6.6 umol/g. No untreated HCT116 pool time course or
  paired medium+lysis release; no stored-carbon state or death-release parameter
  promoted; engine unchanged.
- 6 observation/assay audit: added
  `examples/metabolism/observation_evidence.csv`, `observation.py`,
  `tests/test_observation.py` (`1 passed in 0.01 s`). Recorded resolved/missing
  inputs for Mao (6.56 mm/30.49 mm2/5 uL sampling; missing replicates/mixing/
  evaporation), Rousset (drop/sensor assumptions; missing raw traces/drop shape),
  Blondeel (schedule/late balance; missing volume/evaporation/viable integral),
  Murphy (5000 cells/200 uL/days3,7 replacement/frozen readouts; missing
  replicate sections/segmentation and engine spheroid readout pipeline). No new
  observation model promoted.
- Observation update: fetched Blondeel protocol PDF (`spheroid_characterization.pdf`);
  protocol gives 96-well PrimeSurface ULA working volume 200 uL/well,
  semipermeable sealing membrane, partial refresh leaving 100 uL. Converted
  days4-11 means at 200 uL: glucose loss 585 nmol, lactate gain 3120 nmol,
  glucose-only lactate ceiling 1170 nmol, excess 1950 nmol per spheroid.
  Still unconfirmed whether Fig3b used exactly 200 uL plus measured evaporation/
  cell-free controls/viable integral. Updated observation.py/test (2 passed),
  observation_evidence.csv, README, evidence/feature-map/goal.
- Observation cross-check: Blondeel days4-11 average lactate rate 3120 nmol /
  (7*24 h) =18.57 nmol/h per spheroid, vs Schmid 2016 Fig5a 2.21 nmol/h from one
  480 um perfused HCT116-eGFP spheroid (ratio8.40). Blondeel spheroid size and
  viable-cell integral are unavailable, so per-cell comparison is not valid;
  observation.py/test now 3 passed.
- 1d glutamine evidence matrix: added
  `examples/metabolism/glutamine_evidence.csv` and loader in `glutamine.py`;
  `tests/test_glutamine.py` now `4 passed`. Five HCT116 studies recorded:
  Gaglio 2020 ratios, Hao 2016 absolute WT/mutant 76.8/97.4 fmol/cell/h at 2 mM,
  Kandasamy 2021 relative KRAS 3H-Gln uptake, Umezaki 2026 hypoxia/aspirin
  intracellular Gln, Frezza 2011 1% O2 intracellular Gln. No concentration series
  or absolute glutamine/glutamate flux; no engine parameter promoted.
- 1b fresh WM164 adaptation validation: generalized
  `melanoma_adaptation.py` with `--cell-line`; froze manifest in
  `output/tumor-biology/melanoma-adaptation-wm164/freeze.json` (63 constant
  normoxia/hypoxia spheroids, 40 day-2 training switch, 28 day-4 held-out switch;
  hypoxic rows excluded all53, training6, held-out8). Fit gives recovery time
  2.0756 d, training aggregate 60.70 um, held-out aggregate69.82 um; all readouts
  fail frozen tolerances: held-out outer30.10, inhibited50.29, necrotic76.14,
  hypoxic101.33 um; training60.70 aggregate all fail. Added regression test;
  tests/test_melanoma_adaptation.py 4 passed in9.37 s. Fresh cell line failure
  preserved; no extra adaptation state/timescale or engine change promoted.
- WM164/WM793b residual diagnostics: added `diagnostics.json` output in
  `melanoma_adaptation.py` with constant-endpoint and per-day switch bias/RMSE.
  WM164 constant normoxia aggregate RMSE 61.96 um, hypoxia 32.96 um (WM793
  normoxia 18.39, hypoxia 30.75). WM164 held-out day-4-switch day6 hypoxic bias
  -159.64 um (n6 after mask) / necrotic -81.14 um (n14), day8 necrotic bias
  +54.02 um; WM793 held-out day6 hypoxic bias 0.0 / necrotic -3.13, day8 hypoxic
  -6.40 / necrotic -3.30. Test updated (4 passed in 9.37 s). Diagnosis recorded:
  baseline/core-clearance or hypoxic-readout history bias precedes extra state.
- Adaptation mechanism check: Murphy methods add 100 uM pimonidazole 3 h before
  fixation at each endpoint (hypoxic radius reflects current 3 h window, not
  days-long adduct history). Added reproducible
  `examples/tumor_biology/melanoma_alpha_variant.py` testing separate alpha
  oxygen-consumption recovery timescale, fitted only on day-2 training switches:
  WM164 training59.79/held-out67.34 um (vs single60.70/69.82; hypoxic93.6 vs101.3,
  necrotic72.6 vs76.1, but outer35.0 vs30.1 and inhibited53.7 vs50.3); WM793
  training25.34/held-out20.02 (vs25.93/19.80). Candidate improves one cell line
  modestly but worsens other readouts/cell line and all tolerances still fail;
  not promoted. Added equivalence test (tau_alpha=tau reproduces single memory);
  tests/test_melanoma_adaptation.py 5 passed.
- Bug fix + corrected WM164 benchmark: `build_manifest` initial outer radii were
  still taken from default WM793 rows for WM164; fixed cell-line scoping.
  Corrected WM164 freeze initial means normoxia288.73, hypoxia236.16, held-out
  switch day4 251.84 um. Refit: tau0.546 d, training agg60.80, held-out67.44;
  held-out outer13.83 passes, inhibited101.97/necrotic38.78/hypoxic78.10 fail;
  constant baseline normoxia49.01/hypoxia37.31; held-out day6 hypoxic bias-52.95
  (n6)/necrotic-22.06, day8 hypoxic-84.31/necrotic+20.67. Reran alpha variant:
  WM164 training57.70/held-out63.60 (all readouts improve vs single; hypoxic
  77.45, inhibited93.09, necrotic36.52, outer13.45; tau1.224, tau_alpha0.123 d),
  WM793 unchanged held-out20.02 worse than single19.80. Still all fail frozen
  tolerances; no extra state/engine change promoted. Tests 5 passed in9.87 s.
- WM164 corrected-baseline diagnosis: constant normoxia residuals overpredict
  necrotic radius day3/4 (+70.5/+80.6 um), underpredict hypoxic day2 (-55.5),
  inhibited sign flips; constant hypoxia overpredicts hypoxic day4/6
  (+54.8/+58.4) and underpredicts inhibited day8 (-43.0). Fitted tau_alpha
  0.12 d is effectively instantaneous alpha recovery (tau_alpha~0 gives same
  WM164 training57.70/held-out63.60 and WM793 held-out20.02). Original Murphy
  MATLAB reoxygenation model includes a separate necrotic-volume state with
  core-clearance/infilling terms (lambdatilde, nu, tau_lambdatilde); next test a
  minimal delayed core-volume candidate against WM164/WM793 before promoting
  state. Tests strengthened (5 passed).
- Delayed core candidate test: added
  `examples/tumor_biology/melanoma_core_variant.py` + equivalence test
  `tests/test_melanoma_core_variant.py` (tau_core=0 reproduces baseline). Fitted
  tau_core on constant normoxia/hypoxia + day-2 training only: WM164 tau_core
  0.790 d, training aggregate60.80→52.50, held-out67.44→60.65 (hypoxic78.10→
  60.68, inhibited101.97→86.88, necrotic38.78→57.33 worse, outer14.10); WM793
  tau_core0.214 d, training25.93→25.76, held-out19.80 unchanged. All tolerances
  still fail; core dynamic state not promoted. Added separate formation/clearance
  fit: WM164 tau_form0.79027/tau_clear0.79725 d with identical errors, WM793
  tau_form0.21366/tau_clear0.21379 d; no evidence for distinct timescales. Test
  added (tau_form=tau_clear equals single); core tests 2 passed.
- Observation/segmentation detail: downloaded Murphy S1 File (PMC9876349 S1 PDF);
  Text B reports manual post-processing, 20-point ImageJ polygon for blurred
  central FUCCI necrotic core, pimonidazole signal boost 1.1->2, processing
  with/without std filtering and manual choice due to signal gradient, and manual
  polygon fallback for hypoxic radius. Segmentation uncertainty not quantified;
  added to observation_evidence.csv, feature-map, adaptation-goal. No new state
  promoted.
- WM164 core mechanics evidence: Murphy S1 F states WM164 prediction intervals
  are wider due to greater variability and brightfield time-lapse (Movie S3)
  shows necrotic-core mass moving to the periphery and exiting the spheroid.
  Added to observation_evidence.csv, feature-map, adaptation-goal. Core-radius
  relaxation alone cannot capture this transport/expulsion; no engine state
  promoted.
- Movie S3 check: downloaded PLOS S3 Movie (`S3_movie.mp4`, 1280x944, 74
  frames, 2 fps, 37 s) into sources/murphy2022/paper. Simple dark-threshold
  tracking (Gaussian blur, threshold<60) follows a growing dark shadow (largest
  component area ~69k px frame0 to ~160k px frame73; centroid offset from
  spheroid centroid ~10-17 px) rather than an isolated disappearing core; radial
  intensity profiles are dark at center and rise to background. Brightfield
  shadow/core separation and mass-expulsion tracking need calibration; no
  quantitative core-expulsion parameter extracted. Recorded in
  observation_evidence/feature-map/adaptation-goal.
- Calibrated S1/S2/S3 tracking: downloaded S1 Movie (WM983b ts2.5, 74 frames, 2 fps) and S2 Movie (WM983b ts5.5, 170 frames, 4 fps), extracted Figure AA panels from the PDF form XObject, and calibrated red/cyan overlays (mean abs errors 2.01 px outer radius, 0.92 px core radius, 1.83 px outer centroid, 2.20 px core centroid) in `examples/tumor_biology/murphy_core_tracking.py` with `murphy_figure_aa_overlays.csv`. Tracker (quadratic illumination background, core-fraction 0.05, outer-fraction 0.80, full-frame threshold sensitivity 0.04-0.06): S1 outer radius 123.4→175.4 px, core 55.9→11.7 px, min 7.5 px, max core offset 1.15 outer radii at 49.3 h, max 18 significant fragments; S2 outer 142.2→219.9 px, core 89.5→150.1 px, min 64.0 px at 44.7 h, max offset 0.48 at 66.6 h, final offset 0.07, one fragment; S3 outer 175.5→258.8 px, core 72.4→133.4 px, min 6.4 px at 23.7 h, max offset 0.98 at 25.6 h (full-frame sensitivity 0.73-0.99 across core fractions 0.04-0.06), final offset 0.06, max 7 significant fragments, and outer threshold unstable near 28 h shadow. Movies lack scale bars and projection tracking cannot measure out-of-plane mass; qualitative non-radial core motion/expulsion is supported but no unique expulsion rate/mechanism was promoted. Outputs in `output/tumor-biology/murphy-movies/tracking-summary.json` and `S1/S2/S3_tracking.csv`; tests `test_murphy_core_tracking.py` 4 passed.
- Lactate evidence consolidation: added `examples/metabolism/lactate_evidence.csv`, `lactate_evidence.py`, and `tests/test_lactate_evidence.py` (2 passed), documenting Grassian 21%/2% yields, Barnes untreated/acidic-pH rates, Gaglio ratio, Tidwell 2D/3D series, Blondeel 0-11 d, Saoub 21/1/0.1% O2, Schmid perfused spheroid, and Montal 2019/Don 2018 relative 13C3-lactate/MCT context. No absolute HCT116 lactate import/oxidation flux or paired time-resolved pH/lactate buffer dataset exists; no import or pH mechanism was promoted. Full-frame Murphy tracker sensitivity was previously updated (S3 offset range 0.73-0.99 across core fractions 0.04-0.06) and tests passed (14 passed).
- Snapshot observation readout: added `examples/tumor_biology/spheroid_readout.py` and `tests/test_spheroid_readout.py` (`5 passed`, including synthetic known outer/inhibited/necrotic/hypoxic boundary recovery). Computes outer radius from convex hull of cell disks, inhibited boundary where live cycling fraction crosses 20% using serialized cycle-phase codes, necrotic radius from dead cells with serialized necrosis model (code 101), and hypoxic radius where oxygen field crosses 1.32% (0.2mM=21% default conversion). Supports equatorial slab or projection and reads Snapshot cell/field data. Smoke run on `output/real-simul/h200-smoke/metabolism-cli`: 1 cell, outer radius 8.41 µm, other radii 0. Not validated against Murphy confocal segmentation; explicit assumptions, no mechanism promotion.
- H200 audit after evidence/benchmark additions: `177 passed in 19.09 s` on GPU1
  for `tests/test_metabolism.py` + `tests/test_validation.py` with
  `--require-gpu`; 1-vs-4 GPU parity `test_peer_fixed_field` passed in `2.40 s`
  on GPU0-3 with `--gpus 4`. No native code rebuilt this turn; existing build
  artifacts verified.

## Slice 3: engine change justified by the melanoma held-out discrepancy

- Changed saturable uptake to allow an optional positive
  `MichaelisMenten.hypoxic_uptake_factor` (default 1) in Python and YAML, scaling
  `max_rate` linearly with existing `hypoxia_memory` toward
  `max_rate * hypoxic_uptake_factor`. Works for any uptake substrate (e.g. oxygen),
  not only glucose through `Glycolysis`.
- Validation: unknown fields rejected, nonpositive/nonfinite factor rejected,
  requires a configured `phenotype.adaptation` response, and cannot be specified
  twice for the same substrate alongside `glycolysis.hypoxic_uptake_factor`.
  Defaults and existing glycolysis behavior unchanged; no new per-cell state.
- Lifecycle: reuses `hypoxia_memory` (type initial value, same-type division copy,
  relocation preserve, type-change reset, no updates on death, snapshot/restart
  column existing); no new checkpoint format fields.
- Shared Kokkos kernel `michaelis_menten::demand` already interpolates
  `max_rate` to `hypoxic_max_rate`; packing supplies the factor. Docs updated in
  `docs/settings-reference.md`.
- Verification after incremental rebuild: `22 passed in 5.77 s`, including new
  typed round-trip/conflict test, GPU test showing memory=1 gives oxygen uptake
  `0.25 * 3.81 * 0.2 / (0.00133 + 0.2)` fmol/cell/min and decayed memory, existing
  glycolysis switch/restart, invalid YAML cases, and missing-adaptation rejection.
- Not yet done: fitting adaptation response times on reserved switch protocols and
  predicting another switch; adding an agent-based WM983b benchmark run.

## Slice 4: multi-H200 checks

- 1-vs-4 GPU partition parity: `pytest --require-gpu --gpus 4
  tests/test_multi_gpu.py::test_peer_fixed_field` passed in 3.32 s; field was above
  the distributed threshold; 1-GPU and 4-GPU outputs had identical files and
  summaries, all four devices reported nonzero mapped work.
- Four independent single-GPU trials of the coupled tumor-biology example on
  GPU0-3, seeds 101-104, separate config/run/log directories under
  `output/tumor-biology/trials/seed-*/`: all exited 0, simulation time 1 min,
  4 cells, 3 lineage events; simulation wall 0.0161-0.0187 s. Summary:
  `output/tumor-biology/trials/summary.json`.

## Unresolved / next smallest experiments

1. HCT116: obtain measured well volumes, cell-free evaporation controls, time
   series/intracellular lactate, and isotope tracing before choosing membrane
   transport or stored-carbon state.
2. WM983b: the frozen normoxia model fails both calibration tolerance and
   held-out hypoxia; next test is fitting the new adaptive uptake factor and
   response times on one reserved switch and scoring a different switch/cell line
   without refitting, keeping calibration and held-out outputs in separate
   directories. WM793b day-4 holdout from a day-2 single-memory fit (v2
   observation rule) improved aggregate error over training (19.8 vs 25.9 um)
   but failed every frozen tolerance; test separate core clearance and
   proliferation timescales, and check mechanics before adding engine state.
3. Engine: add a WM983b agent-based model/readout pipeline only after the
   adaptation hypothesis and readout definitions are fixed; check whether
   pressure vs waste inhibition is needed for `Ri`.
4. Remaining engine plan gaps from the audit (checkpoint boundary cursor, lineage
   event distinctions/queries, matrix redraw-only guidance, vessel net-transfer
   output) need targeted tests/data before changing defaults.

- Glutamine literature pass closed under calibrate-biology stopping rule: original methods, supplement, and deposited data already checked; Gaglio 2020 MOESM2 absolute flux units remain unresolved, supported ratios retained, Hao 2016 remains a single 2 mM absolute condition; no engine parameter promoted. Reopen only with a new measurement that can change a pending modeling decision.

- Fresh-switch endpoint-consistency repair: added `examples/tumor_biology/melanoma_core_fresh_switch.py` and `tests/test_melanoma_core_fresh_switch.py` (6 passed combined with glutamine tests). Legacy `critical=rc_n/sqrt(alpha(m))` misses fitted hypoxic endpoint (WM164 835 vs 258 um); repaired linear endpoint interpolation fit on constant + day-2 reoxygenation only gives fresh untouched WM164 deoxygenation aggregate RMSE 76.28 um (tau 1.054 d; outer 36.78, inhibited 109.72, necrotic 76.48, hypoxic 63.50) vs legacy 192.86 um (tau 0.411 d; 68.93/240.79/145.06/254.96); delayed core tau_core0.019 d slightly worsens to 76.45 um. All frozen WM164 tolerances still fail; no engine state promoted. Next: audit repaired fresh-switch residual/hypoxic-readout bias and freeze repaired-mapping validation contract before engine change.

- Repaired fresh-switch residual audit: WM164 deoxygenation repaired-mapping per-day biases are outer +34.8/+37.1/+11.7/+24.9 um, inhibited -110.2/-121.2/-68.1/-88.5 um, necrotic -8.3/+28.4/+85.8/+96.3 um, hypoxic +23.9/+42.3/+56.2/+32.5 um on days3/4/6/8; delayed core changes <1.2 um. Frozen validation contract added to adaptation-goal: constant endpoint and day2 recovery fits fixed, legacy baseline and existing readouts/weights/tolerances, score remaining untouched reserved WM983 deoxygenation without refit or retuning; no engine promotion until independent validation; failed forecasts preserved.

- Independent WM983 deoxygenation validation of repaired endpoint mapping: fixed frozen contract (constant WM983 normoxia/hypoxia endpoint fits once; WM164 repaired tau=1.053584 d fixed because WM983 has no post-day-2 reox training rows; existing readouts/equal weights/WM983 benchmark tolerances). Repaired mapping reduces aggregate RMSE from legacy 116.77 um (outer38.95, inhibited148.56, necrotic81.36, hypoxic155.99) to 40.62 um (outer21.71, inhibited51.27, necrotic46.02, hypoxic37.15), but all four readouts still fail tolerances (9.32/19.92/14.36/14.35 um). No engine promotion; next action is next unblocked metabolism lever/data-gap audit, not further adaptation tuning.

- Observation/assay bookkeeping follow-up: added `examples/metabolism/assay_volume.py` and `tests/test_assay_volume.py` (3 passed) for well-mixed mmol/volume conversion, serial sample removal/replacement, partial refresh, evaporation, and Mao serial 5 uL sampling bounds. At 200 uL, 3x5 uL samples change concentration by at most -7.3% (zero-glucose fresh replacement) or leave concentration unchanged when removed without replacement (7.5% of amount removed), so sampling geometry alone cannot explain Mao's low-supply residual (~11 SD). Added to `observation.py` summary and work plan; no engine change.

- Blondeel volume-bound audit: at fixed volume the days4-11 lactate excess is 1950 nmol (9.75 mM at 200 uL); the alternative water-loss scenario closes exactly if wells lose 20.39% total water over 7 days (40.77 uL of 200 uL), equivalent to a mean loss of 2.91%/day (5.82 uL/day linearly from 200 uL) or a constant proportional loss of 3.20%/day (6.41 uL on day 1, declining thereafter); `blondeel_excess_for_water_loss` gives the residual as a function of measured water loss. This does not identify storage/death/other-substrate release; a cell-free evaporation control below the 20.4% bound is required. No engine change.

- Storage-volume and acidity-buffer standalone audits: `assay_volume.blondeel_storage_bound` shows fixed-volume Blondeel excess (1950 nmol lactate / 975 nmol glucose-equiv) at an assumed500 um spheroid diameter needs ~14.9 M glucose-equiv per spheroid volume (175.5 ug, 268% wet mass), and even at1000 um needs1862 mM /33.5% wet mass; Blondeel size is not recorded, so this is an explicit scenario bound, not a cell-pool measurement. `acidity.buffer_sensitivity_check` gives HEPES beta1mM0.559 and40mM22.36 mM/pH; linear buffer-only gradient ratio40/1mM is0.328 with bicarbonate (0.025 without) vs observed0.774 (Hulikova0.243/0.314), so active H+ transport is required and no pH field is promoted. Tests assay_volume/acidity8 passed.

- Fatty-acid methods audit (Lin 2024, PMC11016156): full protocol checked; HCT116 at70% confluence in high-glucose DMEM, medium replaced with100 uM BSA-[U-13C16]palmitate +10% dialyzed lipid-stripped FBS for24 h, >90% depletion, ~20% desaturated WT vs7% SCD1 KO, ~100 nmol lipid glycerol in50 uL NMR tube (~2 mM). Cell count, medium volume, plate format and time course are not reported, so no per-cell uptake/oxidation flux can be computed; added `lin_depletion_flux_bound` calculator + `lin_2024_method_audit` and tests; no engine parameter promoted.

- Remaining fatty-acid methods audit: Zaytseva 2015 (PMC4662462) HCT116 1.5e4 cells/well XF96,24 h plating +1 h equilibration, XF Palmitate-BSA FAO kit per manufacturer, fluorescent uptake unchanged (data not shown) but no medium volume/exact palmitate concentration/time or amounts; Itzenhauser 2026 (PMC13634124) 6-well4.5e5 cells/well low-glucose DMEM,24 h adhesion, oleate-BSA; no HCT116 well volume or supernatant FFA/TG curves; Giudetti 2026 (PMC13090646) 0.2mM PA/OA24h, 1e4 cells/well viability/Seahorse, n=6 proteomics, no depletion time course. Added `method_audits` to fatty_acids.py and tests; no per-cell flux or engine parameter possible.

- Respiration/ATP evidence audit: added Alderweireldt 2026 (`10.1038/s41598-026-43267-4`, PMID41917077) HCT116 spheroid study to `respiration_evidence.csv`: agarose/Matrigel spheroids (~48/well), Seahorse XF DMEM pH7.4 with glucose10mM/glutamine2mM/pyruvate1mM combinations, 3h nutrient challenge, UT controls alongside HEM/KYN, injections 2DG/etomoxir/BPTES/UK5099/oligo/FCCP/rot+antimycin. Values are relative figure-level OCR/ECAR, triglyceride/glycogen gene expression; Matrigel prevented protein normalization and no absolute per-cell OCR/ATP or fatty-acid flux exists. Tests updated; no engine parameter promoted.

- Biomass evidence methods audit: Gaglio 2020 biomass reaction flux is in unstated arbitrary units, has 15 components omitting complex lipids/nucleotides, and cannot be converted to fmol/cell/h; Moscardo Garcia 2021 benchmarks seven model biomass formulations showing predicted growth/essential genes depend on them, but BOFdat used HeLa omics because human data access was restricted and no measured HCT116 composition was reported; Mao 2018 gives doubling ~19/22 h and cell volume1.2 pL but no dry mass/composition; Shestov 2014 ~100 fmol/cell/h total glucose uptake includes maintenance and growth with no allocation. Absolute growth-coupled biomass demand cannot be bounded from existing data; marked biomass data-gap and no engine sink/rate promoted. Added `method_audits` + tests.

- Cross-lever carbon/oxygen/ATP balance audit: added `examples/metabolism/cross_lever_balance.py` + `tests/test_cross_lever_balance.py`. Barnes untreated (506 glucose/995.6 lactate) has98.4% glucose carbon to lactate and residual O2 gap179.4 fmol/cell/h after residual glucose oxidation; closing it requires fully oxidizing52% of Hao WT (41% mutant) or16% of Gaglio-scaled glutamine uptake (246 fmol/cell/h from GLN/Glc0.4867), while Grassian21 residual glucose alone exceeds Mao O2 max by88.8 fmol/cell/h. Named unresolved sinks: glutamine oxidation fraction, fatty-acid oxidation, lactate recycling, biomass/other carbon, assay/oxygen/condition differences, no ATP/P/O; no engine coupling parameter promoted.

- Consolidated standalone verification after evidence/assay/balance additions: combined assay/observation/acidity/biomass/fatty-acid/glutamine/lactate/respiration/turnover/cross-lever/readout tests `30 passed in 0.17 s`; combined membrane/lactate/melanoma-switch/core/tracking/fresh-switch tests `22 passed in 13.87 s`. No native build or engine change was made in these turns; prior H200 native checks remain the engine verification record. Remaining data-blocked levers and next measurements: HCT116 membrane/assay raw replicates and evaporation; absolute lactate import/oxidation and paired pH/lactate buffer time course; glutamine concentration series/absolute units (closed); fatty-acid cell count+volume+depletion time course; respiration OCR+13C oxidation+ATP/P/O in one assay; measured HCT116 macromolecular biomass composition/flux; untreated HCT116 intracellular storage/death-release time course; calibrated Murphy section-level engine readout and segmentation uncertainty; current adaptive core repair remains diagnostic only because all frozen tolerances fail.

- Targeted biomass/storage literature search: Europe PMC queries for HCT116 biomass/macromolecular composition, dry weight plus protein/RNA/DNA/lipid, and glycogen+lactate+intracellular returned no primary measured HCT116 composition/flux; hits were reviews/models/unrelated. Recorded `literature_search` in biomass.py; biomass absolute demand remains data-blocked, reopening requires measured HCT116 composition/dry mass/flux.

- Targeted storage/turnover literature search: queries for HCT116 intracellular lactate/glycogen time course, lysis plus lactate/glucose release, and stored carbon found no primary untreated HCT116 pool time course or paired death/lysis medium release. Recorded `literature_search` in turnover.py; storage/turnover and lysis release remain data-blocked pending paired pool+medium/viability time courses and cell-free evaporation controls.

- Reconciliations: `assay_volume.blondeel_volume_bound` now distinguishes fixed-volume excess (1950 nmol) from the alternative 20.39% total water-loss scenario, and separates mean daily loss (2.91%/day, 5.82 uL/day linearly from 200 uL) from constant proportional loss (3.20%/day, 6.41 uL on day 1, declining thereafter). `melanoma_core_fresh_switch.decision_text` now uses actual cell line; saved WM983 decision corrected without refitting or changing failed predictions (aggregate40.6162 um; outer21.7127, inhibited51.2732, necrotic46.0243, hypoxic37.1494; all tolerances fail). Map row3/row5 stale next actions corrected.

- Murphy observation-model sensitivity (Murphy 2023 WM983b normoxia day8, predicted spatial radii outer311.00/inhibited176.81/necrotic142.39/hypoxic178.72 um vs observed297.65/204.36/113.43/177.36; residuals +13.35/-27.55/+28.96/+1.37; tolerances9.32/19.92/14.36/14.35): added `examples/tumor_biology/section_observation_sensitivity.py` + `tests/test_section_observation_sensitivity.py`. Existing saved engine snapshots are 2-D z=0 with1-4 cells, so slab10 vs projection outer difference0; they cannot match 3-D WM983b geometry. Synthetic 5000/15000-cell 3-D snapshot from saved predicted radii (sensitivity-only) shows full 2-D projection breaks inhibited radius (0 vs ~174 um) by mixing z layers, while centered5-40um slabs shift outer<=4.87, inhibited<=3.10, necrotic0 um; none of those plausible section choices explain residuals. Only extreme1um slab (-18.3 outer) or80um off-center section (-13.4 outer) can explain the outer residual; inhibited/necrotic residual magnitudes exceed max section-selection range. Decision: section uncertainty cannot explain inhibited/necrotic discrepancies and only extreme outer shifts can; no retuning and held-out data untouched. Next: use an independent calibrated section-thickness/center measurement before claiming section selection effects.

- Jain et al. 2012 (PMC3526189) NCI-60 Database S1 access issue: published PMC file link returned HTML, NIH public bucket lists only XML/TXT/JSON, Europe PMC did not return workbook; classified as access issue, not missing evidence; paths not retried; no Jain target values inspected. Frozen external HCT-116 prediction recorded in `docs/plans/tumor-biology/jain2012-frozen-prediction.md`: existing yield1.6499 conditional lactate model vs simpler2.0 baseline, untreated HCT-116 rows only, per-cell compatible rates/units, equal weights, reported SEM/2-SEM or predeclared20% tolerance if absent, no refit; preserve failure or mark incompatible.

- Observation model follow-up: synthetic WM983b day8 oxygen-conversion sensitivity (slice10um, radial_bins60) gives hypoxic radius 170.28/173.16/174.31/175.47/176.63 um for assumed normoxia 0.18/0.19/0.20/0.21/0.22 mM O2; a +/-0.02 mM conversion uncertainty shifts hypoxic radius by about +/-3 um, similar to the +1.37 um day8 residual and much smaller than held-out hypoxic residuals. Homogeneous simpler baseline has outer305.76 um and zero internal radii; spatial prediction outer311.00 um. No parameters retuned.

- Held-out WM983b hypoxia day6 sensitivity (same synthetic geometry, no fitting): predicted spatial outer182.66/inhibited0/necrotic137.12/hypoxic173.54 vs observed241.94/174.11/134.20/198.34; residuals model-observed outer-59.28/inhibited-174.11/necrotic+2.92/hypoxic-24.79. Section selection range outer18.1/inhibited0/necrotic22.0 um; plausible centered5-40um slices cannot explain any residual; extreme sections cannot explain outer or inhibited, only necrotic +2.92 is within extreme range. Oxygen normoxia conversion0.18-0.22 mM shifts held-out day6 hypoxic radius164.2-171.0 um (about±3.4 um), far below the -24.8 um hypoxic residual. Conclusion: neither section-selection nor O2 conversion uncertainty explains the large held-out WM983b failures; preserve failed model and do not retune on held-out data.

- Necrotic-readout definition sensitivity: on the same synthetic snapshots, using Murphy area-equivalent core radius (convex hull of dead-cell disks) instead of max dead-cell extent reduces day8 necrotic radius141.94->136.57 um (residual+28.51->+23.13 at10um slab, still above14.36 tolerance; at5um slab130.54 residual+17.11) and held-out day6 137.28->134.38 um (residual+3.08->+0.18). It does not rescue outer/inhibited failures or change the no-retuning decision. Park observation-section uncertainty until measured confocal section thickness/center and segmentation metadata exist; next ready evidence/observation test remains.

- Outer-readout definition sensitivity: at10um centered slab on synthetic WM983b day8, Murphy area-equivalent radius304.94 um vs max-extent simpler baseline310.92 um (intended saved prediction311.00); outer residual vs observed becomes7.29 um (inside9.32 tolerance) vs saved prediction13.35 um. This shows observation geometry can contribute ~6 um and can move outer readout inside tolerance, but inhibited/necrotic/hypoxic failures remain and held-out day6 outer remains-59.3 um (area179.93/max-extent182.61 vs observed241.94). No retuning; park section/definition uncertainty with measured confocal thickness/center/segmentation reopening condition.

- GPMM Table S3 CO_HCT_116 diagnostic comparison (new local data `output/tumor-biology/sources/gpmm/ACEL-21-e13595-s002.xlsx`, source `10.1111/acel.13595` PMC9009231 reanalysis of Jain PMC3526189; Table S3 only, other sheets/cells ignored): froze `examples/metabolism/gpmm_hct116_freeze.json` before reading P46/P48/P49/P50/P65. Labels/header P2 CO_HCT_116/unit mmol/L/min verified; all five numeric finite, no censoring flags/missing; standard Recon3D sign convention verified by glucose/glutamine negative and lactate/glutamate positive. Observed: glucose -1.55119, glutamine -0.35379, glutamate +0.020639, glycine -0.0096549 (uptake!), lactate +1.99305 mmol/L/min. Ratios: lactate/glucose1.28485 vs frozen model1.64990 (abs error0.365) and stoichiometric2.0 (0.715), historical Barnes/Gaglio1.97 also miss; glutamine/glucose0.22808 vs Gaglio0.48673 bounds[0.369,0.638] (err0.259, outside); glutamate/glutamine0.05834 vs Gaglio0.16392 bounds[0.124,0.216] (err0.106, outside; zero simple comparator err0.058 better); glycine net exchange -0.02729 per glutamine uptake opposite predeclared release sign (Gaglio near-zero/wide bounds model magnitude3.9e-7). Assumption failures: glycine directional sign, two Gaglio ratio bounds, and unreplicated single processed column lacking assay/cell/volume/SEM/cell-count metadata. No pass/fail threshold/refit/engine promotion; failure preserved.

- Independent eLife Figure 3—figure supplement 1B HCT116 comparison (Chang et al. eLife 107123, DOI10.7554/eLife.107123, PMC13734678; `output/tumor-biology/sources/elife107123/fig3s1-data3.xlsx` Sheet B only): froze predictions in `examples/metabolism/elife107123_freeze.json` before reading B7:G7. Verified merged headers B1:D1 +serine and E1:G1 -serine, row A7 HCT116, n=3 per condition, all positive finite ratios, no missing/censor. Assay metadata: 6-well 40k cells/well,2mL,72h, ±serine in 10% dialyzed FBS DMEM treatment media; YSI glucose/lactate with standard curves; cell-free blanks, initial/final cell counts and media volume for evaporation, rates normalized to AUC exponential growth. Observed +serine replicates1.17552/0.84959/0.75974 mean0.92828 SD0.21878; -serine0.66946/0.57670/0.65872 mean0.63496 SD0.05074. Frozen model1.64990 abs errors0.72162/1.01494 exceed 2SD tolerances0.43756/0.10148; stoichiometric2.0 errors1.07172/1.36504 worse; model beats comparator but fails frozen test both conditions; no refit/engine promotion. Independent HCT116 assay ratio is substantially below previous HCT116 studies; transfer/medium/normalization assumption remains unresolved.

- eLife assay-normalization audit: methods specify treatment media based on low-glucose DMEM without amino acids/sodium pyruvate, supplemented to 25 mM glucose and 0.4 mM glycine (±400 µM serine) with 10% dialyzed FBS; 40,000 cells/well in 6-well, 2 mL, 72 h; glucose/lactate by YSI-2900 with standard curves, parallel cell-free media blanks, measured final media volume/initial-final cell number, rates normalized to AUC of exponential cell growth. Because the reported endpoint is lactate/glucose ratio, the common AUC, cell-count, media-volume, time, and blank/evaporation corrections cancel (assuming both metabolites measured in the same well sample); normalization cannot explain the low ratios0.928/0.635. The discrepancy is therefore assay/medium/time/substrate handling (25 mM glucose, ±serine, no pyruvate, 72 h) or unmeasured lactate consumption/other carbon; it rejects the fixed proportional yield transfer, with no refit/engine promotion.

- Coupled established-process benchmark (priority build): `examples/metabolism/coupled_switch.py`, `coupled_switch_freeze.json`, `coupled_cells.csv`, `tests/test_coupled_switch.py`. One 20,000 um^3 voxel, two HCT116 cells in same voxel; initial glucose0.5mM (10fmol), oxygen0.02mM fixed boundary switching to0.2mM at1.0min, glutamine2mM, lactate/glutamate0; uptake glucose4.272/Km0.092, oxygen3.81/Km0.00133, glutamine2.56/Km2.0 (Hao 2mM rate1.28 under explicit assumed Km2); glycolysis1.6499 normal / factor2.4897+hypoxic yield1.8820; conversion0.16392; hypoxia memory threshold0.05mM induction1/recovery2min. Frozen independent Python reference before native run: full final fields glucose0/lactate0.8639/glutamine1.75134/glutamate0.04076/oxygen0.2mM, memory0.3834, cumulative glucose10.0/lactate17.278/glutamine4.973/glutamate0.815/O2 7.167fmol; no_conversion glutamate0 only; no_glycolysis lactate0 only; no_memory lactate0.82495/cumulativeO2 9.17. Native H200 GPU1 (`project_gpu`, compact snapshots, CUDA_VISIBLE_DEVICES=1) matched reference with zero errors for all four cases; budgets closed; low-O2 supply-limited0.4fmol/step; glucose depleted at1.25min; pairwise plus enabled/disabled changes match. Checkpoint at1.0 before switch (`--checkpoint-interval 1.1`) resumed through switch outputs1.25/1.5/1.75/2.0 and final cells/fields exactly equal uninterrupted. `tests/test_coupled_switch.py` 2 passed in3.70s. Default behavior unchanged; no engine mechanism added in this coupled step.
- Membrane exchange implementation (Mao S1 Eq. S8): inspected S1 Text lines 122-126 and confirmed `U=(K_in C_ex-K_out C_in)V_in^(2/3)` with membrane mass-transfer coefficients and separate extracellular/intracellular ODEs; 1 mM = 1e-3 fmol/um^3, so `U=1e-3 V^(2/3)(kin C_ex-kout C_in)` fmol/min. Added typed Python `MembraneExchange(substrate,kin,kout,initial_concentration)` and `Metabolism.membrane`, YAML `phenotype.metabolism.membrane[]` validation (requires uptake, positive finite kin/kout, nonnegative finite initial, duplicate rejection), and preserved default direct-uptake path. Added per-type/substrate membrane parameters and per-cell intracellular substrate amount column; shared Kokkos kernel solves coupled backward-Euler membrane exchange + intracellular Michaelis-Menten consumption + shared extracellular concentration per voxel by safeguarded Newton/bisection, including signed net exchange/export, finite supply and nonnegativity; direct-uptake types in the same field are included in the same balance. Snapshot outputs: signed `metabolic_uptake_<s>` (net exchange), `metabolic_consumption_<s>` (intracellular consumption), `intracellular_<s>` (mM, amount/(V*1e-3)); glycolysis/conversion release uses consumption when source substrate is membrane-transported; rule signals `metabolic consumption of <s>` and `intracellular concentration of <s>`. Lifecycle: initial concentration×current volume on seed/insertion, half pool on division preserving concentration, full transfer on ingestion, type change retains pool, checkpoint/restart includes pool, dead cells do not exchange/consume. Coupled membrane benchmark added to `coupled_switch.py` (`--case membrane`) with frozen Python reference before native comparison; uses default cell volume2494 um^3 and illustrative `kin=kout=83.4 um/min` (Eq. S8 equivalent of earlier 7.8493/min at1200 um^3), low oxygen switch same as full. Native H200 GPU1 matched frozen reference in `compare_native` (fields/fluxes/consumption/intracellular) with zero errors over8 frames to2.0 min; checkpoint-resume preserved pool/fluxes/fields exactly. Python membrane prototype now uses explicit Eq. S8 flux with symmetric-rate wrapper; low-supply Mao failure remains unchanged (not used to select parameters). Incremental CLI build and Python extension build (`PYTHON_CFLAGS` with Python3.12 include + limited API, PIC flags) succeeded. Tests after final rebuild: `test_coupled_switch.py`5 passed (including membrane reference/native/restart and assay add-on), `test_metabolism.py` full suite65 passed (including membrane initial/export/consumption-release/rule/division/insertion/ingestion/lysis-release/medium-event/restart), `test_validation.py`147 passed, `test_membrane.py`6 passed; coupled membrane and membrane_assay 1-vs-4 GPU parity byte-identical. FP32 1-vs-4 GPU parity for `coupled_switch.py --case membrane` on GPU0-3 produced byte-identical snapshots and field files (all initial/output/final files true via `filecmp`), including all 8 switch frames. Defaults unchanged; HCT116 kin/kout not promoted because low-supply residual remains.
- Lysis release of membrane intracellular pool: added `lysis_release_fraction` to `MembraneExchange` (Python/YAML validation [0,1], default0) and packed per-type/substrate release fraction in native membrane parameters; snapshot `fraction_released_at_death` now reports configured membrane fractions instead of hardcoded0. Added shared Kokkos `resident_lysis_release` kernel in the transport dispatch: at the first diffusion exchange after a cell enters a `resident_entry::lysis` phase, each configured substrate releases fraction × remaining intracellular amount into its voxel and sets that substrate pool to zero (remaining fraction discarded, no repeated release); fraction0 preserves prior behavior and leaves pool. Applied to membrane intracellular pool only, not the net-exchange `internalized_total_substrates` tracker. Verified with standard necrosis model (pool1mM, fraction0.5): initial fraction0.5; after lysis phase entry next exchange pool0 and field glucose increases by 0.5×2.494 fmol / voxel volume, matching 0.1006235 mM; checkpoint-resume exact final fields/cells; tests in `tests/test_metabolism.py` membrane selection passed and validation tests passed. No calibrated HCT116 lysis fraction is recommended because paired medium-metabolite/viability/lysis data and cell-free controls remain missing per turnover evidence.
- Assay medium replacement/evaporation events: added typed `MediumChange` (`Model(..., medium_schedule=...)`) and YAML `medium_schedule[]` with validation for aligned time <=max_time, known substrate/action, replace fraction0..1 + finite nonnegative concentration, evaporate fraction<1 and no concentration, duplicate step/substrate rejection, and unknown keys. Implemented shared Kokkos kernels scaling/replacing every voxel of one substrate (`replace`: `(1-f)C+f*C_fresh`; `evaporate`: `C/(1-f)`), applied before the boundary schedule at each diffusion step with field-type `medium_schedule` and checkpoint cursor persisted in `Resident_Population::transfer_state` (cursor accessors in field API). Extended coupled benchmark with frozen `membrane_assay` case: 50% glucose replacement with0.5mM fresh at1.25min and20% lactate evaporation at1.5min; Python reference tracks field amounts and cumulative signed event fmol so budgets remain closed; native H200 matched all fields/fluxes/consumption/intracellular/events over8 frames, budget residuals closed, and checkpoint resume across events exact; `test_coupled_switch.py`5 passed and coupled membrane_assay 1-vs-4 GPU outputs byte-identical. Standalone medium event test verifies replace (`1->0.6`) then evaporation (`0.6->0.75`) and checkpoint cursor; validation147 passed, metabolism65 passed, spatial_exchange3 passed. These are explicit assay protocol inputs, not fitted biological or volume parameters; missing measured evaporation/mixing controls remain data-blocked.
- Configurable ingestion transfer for membrane pools: added `ingestion_transfer_fraction` to `MembraneExchange` (Python/YAML validation [0,1], default1) and packed per-type/substrate `transfer` in native membrane parameters; `resident_absorb` now transfers `source_type` fraction of target intracellular pool on ingestion and discards the remainder, with snapshot `fraction_transferred_when_ingested` reporting configured membrane values (one outside membrane entries). Default behavior unchanged; tested ingestion fractions1.0/0.5/0.0 giving concentrations0.5/0.25/0.0 on the two-cell volume-doubling case, typed round-trip and YAML validation. Coupled lysis/reuse/refresh test (`tests/test_coupled_lysis.py`, 2 passed) verifies closed/refreshed medium, donor pool release, neighbor uptake/product response and restart; combined metabolism+coupled switch+coupled lysis suite76 passed, validation149 passed. No fitted transfer parameter promoted.

## Integrated verification on Phoenix, 2026-12-19

The [combined checks and input assumptions](../../../examples/metabolism/README.md#coupled-metabolism-checks)
cover the oxygen switch, substrate competition, product release, membrane
transport, lysis and medium replacements. The 40-layer comparison is a
separate constant-volume exercise. Earlier measurements remain available for
diagnosis and are no longer blind predictions.

- The direct baseline passed 32 native frames over four settings. Integrating
  the native fluxes gave a maximum closed-substrate balance error of
  1.073 × 10⁻⁶ fmol. The restarted time series matched the original saved frames.
  A deliberately inconsistent profile now checks that a budget error smaller
  than the individual concentration tolerance is detected.
- A stress case with 25 mM on both sides and a 10⁻⁵ mM half-saturation exposed
  cancellation in the positive root of the membrane update. Using the stable
  quadratic branch lowered the absolute one-step error from 7.761 fmol to
  3.85 × 10⁻⁵ fmol. These parameters test numerical stability only.
- All eight 40-layer cases passed on a single H200. The largest concentration
  discrepancy across the four mobile profiles was 0.00111 mM, with a maximum
  intracellular error of 0.000418 mM. Full output, inputs and source hashes
  are under `output/tumor-biology/spatial-coupled-verified/`. The 0.10 mM
  condition remains below the paper value. The high-supply comparisons worsened
  with these membrane coefficients.
- The two-cell release test passed with 0%, 50% and 100% release, both in a closed
  medium and with partial replacements. It checks single release, the recorded
  loss of unavailable material, a response in the neighboring cell and exact
  post-checkpoint agreement.
- After the optional-state fix, the pre-feature `coupled-switch-pre-switch.pc`
  restored with identical final cells and fields. The full Python/CLI test
  selection passed 240 tests on the build beginning `a5e64b236d49`. Later active
  changes require their own checks.
- FP64 verification of new metabolism interactions: built `build/fp64/project_gpu` incrementally with CUDA HOPPER90 and ran FP32-frozen coupled `membrane` and `membrane_assay` cases on GPU1 against the independent Python reference using `compare_native`: both returned zero errors across all8 frames with closed budgets, and the FP64 medium replace/evaporate test model produced the expected final glucose0.75 (replace1->0.6, evaporate0.6->0.75). Existing FP64 build did not overwrite `project_gpu`/FP32 artifacts. No parameter or default changed.
- Death release before removal: generalized the membrane-pool release kernel to trigger either at lysis-phase entry (on the next exchange) or immediately before removal commit for apoptotic/other removal, using the same configured `lysis_release_fraction` and discarding the remainder. Added a test with standard apoptosis removal (pool1 mM, fraction0.5, one cell removed at 0.1 min): final field glucose increases from0.1 to the expected0.1006235 mM within2e-5 and final cell count0; no repeat release when pool zero. Existing lysis/necrosis release and coupled lysis test unchanged. Combined metabolism+coupled switch+coupled lysis77 passed, validation149 passed. Docs updated to state death/lysis removal semantics.
