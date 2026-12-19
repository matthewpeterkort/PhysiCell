# Goal: build out cellular metabolism in PhysiCell

## Objective

Build a runnable simulation of untreated human tumor metabolism. Start with
established, source-backed processes. A successful implementation reproduces
the specified equation in isolation and works with the other active processes.
A calibrated parameter set and a prediction on an independent experiment are
separate claims. Keep their status and limitations visible in the feature map.

Use the existing baseline and the latest coupled run when resuming. Treat old
requests to retrieve a supplement or run a test as historical when the record
already contains its result. Preserve negative results and reserve fresh data
when a comparison changes the chosen model.

## Coupled acceptance tests

Start from [the reproducible cases](../../../examples/metabolism/README.md#coupled-metabolism-checks)
and the latest result for the feature. The original oxygen-switch baseline
and the first membrane path now exist. Keep those results intact when adding
a case. Keep isolated unit tests for debugging, then exercise the new
interaction with all compatible processes enabled.

- Update the current todo with the exact interaction, file and pass criterion.
- Extend the nearest existing case. Use `test_coupled_switch.py` for uptake,
  release and oxygen, `test_coupled_lysis.py` for transfer and medium changes,
  or `test_spatial_exchange.py` for diffusion and cell-layer gradients. For
  another process use the relevant subset and explain any incompatibility.
- Compare active and disabled paths and measure at least one downstream
  effect. Close the budget with observed fluxes. Verify default behavior,
  validate the typed config in the native loader, and resume across a change.
- Preserve a failed forecast when adding conditions. Generate new predictions
  before scoring a new case. An older result used to choose a parameter or
  equation is no longer an untouched test.
- Resolve numerical and integration failures before declaring the feature
  verified. Record the commands and artifacts. A calibrated recommendation
  needs compatible measurements and fresh validation.

## Repeated workflow for every lever

1. **Evidence matrix (2-5 papers).** Record DOI/table/figure, human cell line or
   tissue, assay geometry, medium, oxygen/nutrient conditions, units, sampling,
   replicates, and what each measurement can identify. Prefer primary human
   HCT116 or melanoma measurements; label transferred mechanisms/parameters.
2. **Python reproduction and split.** Freeze calibration, held-out and reserved
   conditions, readouts, replicate weights, tolerances and a simpler baseline in
   a manifest before fitting. Reproduce the baseline equation first, then fit
   only identifiable parameters or products; report equation agreement and
   experimental agreement separately. Run held-out prediction once, then seek a
   fresh condition if the result changes the model.
3. **C++ promotion.** Implement the verified equation with typed Python values,
   existing YAML validation, name resolution and packing, shared Kokkos kernels,
   rule/snapshot outputs, and explicit lifecycle policy (initialization, division,
   inheritance, relocation, type change, ingestion, death, reset, restart).
   Preserve defaults and existing checkpoints where possible.
4. **Tests, hardware and record.** Add host/GPU tests for limiting cases,
   conservation, shared voxels, death/division/restart, FP32/FP64 where relevant,
   and Timestep refinement. Build incrementally, run single-H200 smoke
   tests, record commands/timings separately for build/simulation/snapshot I/O,
   then run independent multi-GPU trials or a 1-vs-4 case when relevant. Update
   the feature map and running record immediately.

**Definition of "lined up."** Calibration and held-out error must be compared
with biological-replicate variability (or a declared tolerance justified before
fitting) and the simpler baseline. If a lever cannot be identified, state the
parameter product or data needed instead of overfitting.

## Lever roadmap and starting evidence

| Section | Lever | Starting papers to verify/extract | Target calibration/readout | Status |
| --- | --- | --- | --- | --- |
| 1a Transport/geometry | Glucose membrane exchange, intracellular pool, well/drop geometry | Mao et al. 2018 (DOI `10.1371/journal.pcbi.1006469`, PMID 30356233, Methods/Fig. 2B/Table 1/S1 Text); Rousset et al. 2022 (PMC8803859); Blondeel et al. 2025 (`10.1038/s41596-025-01150-y`) | HCT116 monolayer 0.10/0.50/1.32 mM four-hour series; hanging-drop/spheroid glucose depletion | Extracellular curve implemented; S1 40x164 um depth geometry + 5 uL serial sampling reproduce 0.50/1.32 mM endpoints in bulk but low-supply 0.10 mM residual persists (~0.04 vs 0.0687 mM). Opt-in Eq. S8 reversible exchange + intracellular pool implemented (typed Python/YAML, shared Kokkos, snapshot/rule outputs, lifecycle/restart, coupled membrane benchmark); no HCT116 kin/kout recommendation while low-supply transfer fails |
| 1b Oxygen uptake | O2 Michaelis-Menten, diffusion, hypoxia uptake adaptation | Mao et al. 2018 (oxygen max + assumed Km); Russell et al. 2017 (`10.1038/s41598-017-15325-5` Seahorse); Murphy et al. 2023 (`10.1371/journal.pcbi.1010833` WM983b/WM793b switches) | HCT116 oxygen consumption; WM983b held-out hypoxia; WM793b day-2/day-4 reoxygenation | Uptake + optional `hypoxic_uptake_factor` in engine; WM983b normoxia->hypoxia fails; WM793b single-memory regressions fail structural readouts |
| 1c Lactate exchange | Lactate export yield, import/consumption, MCT directionality | Grassian et al. 2015/2016 (Tables S1/S3); Gaglio et al. 2020 (PMC7523077); Saoub et al. 2025 (PMC13185365); Tidwell et al. 2022 (PMC9109327); Schmid et al. 2016 (`10.1038/micronano.2016.22`); Blondeel et al. 2025; Barnes et al. 2020 (`10.1038/s41416-020-0777-y`) | HCT116 21%/2% lactate yields, 24 h oxygen switches, 11-day supernatant series; 480 um perfused spheroid 2.21 nmol/h; Barnes 24 h 5.6 mM Glc/2 mM Gln rates | Export from realized uptake implemented; frozen benchmark Grassian yield 1.650 fails Barnes held-out (834.8 vs 996±58; z=-2.12; 2-SEM tolerance151.6); reserved Gaglio ratio1.975 predicts999.4; Barnes baseline ratio1.97 and 10 mM lactic acid/13C mechanism recorded; no absolute lactate uptake/import flux or MCT kinetics fitted |
| 1d Glutamine/amino acids | Glutamine uptake, glutaminolysis, anaplerosis, lactate contribution | Gaglio 2020; Hao 2016; Kandasamy 2021; Umezaki 2026; Frezza 2011; DeBerardinis et al. 2007; Hensley et al. 2013 | Human HCT116/melanoma `13C`-glutamine and medium glutamine/lactate/ammonia time courses | Evidence matrix committed (Gaglio ratios, Hao WT/mutant fmol/cell/h, Kandasamy 3H relative, Umezaki/Frezza hypoxia intracellular); generic conversion engine exists; no absolute glutamine kinetics promoted; need concentration/ammonia time series |
| 1e Fatty acids | Exogenous fatty-acid uptake/oxidation and lipid storage | Carracedo et al. 2013 review; Lin 2024 (`10.1016/j.aca.2024.342511`); Itzenhäuser 2026 (`10.1111/jcmm.71393`); Giudetti 2026 (`10.1016/j.mcpro.2026.101554`); Zaytseva 2015 (`10.18632/oncotarget.3783`) | Palmitate/oleate uptake, oxidation, lipid droplet pools; assay oxygen consumption under FAO inhibitors | Evidence matrix only for HCT116; >90% palmitate depletion at 100 µM/24 h mostly esterified, LD/viability and FASN/FAO respiration evidence; no absolute per-cell uptake/oxidation flux; no engine model |
| 2a Glycolysis/carbon | Glycolytic yield, Pasteur effect, carbon balance, delayed release | Grassian et al.; Gaglio et al.; Saoub et al.; Tidwell et al.; Blondeel et al.; Hulikova/Swietach modeling | Blondeel days 4-11 carbon balance; oxygen-dependent yield; time-resolved lactate | Simple proportional release implemented; late interval excess 9.75 mM unresolved (assay volume vs delayed release vs other substrate) |
| 2b Respiration/energy | Coupled O2 consumption, glucose/lactate oxidation, ATP production | Russell et al. 2017 Seahorse; Mao et al. 2018 O2; Gaglio et al. 2020 OCR/ATP; Frezza et al. 2011 hypoxia; Grassian et al. isotope fluxes; Barnes et al. 2020 | Independent O2 consumption, lactate exchange and carbon balance; ATP demand vs supply | Evidence matrix + glucose/lactate/O2 bound (Mao O2 228.6 fmol/cell/h; Barnes O2 gap 179.4 or 78%; Grassian residual glucose needs 317.4); no absolute ATP pool, P/O ratio or ATP production model; no engine parameter promoted |
| 2c Biosynthesis/growth | Carbon/nitrogen demand for biomass, division-coupled consumption | Gaglio 2020 HCT116 biomass reaction; Moscardó García 2021 biomass formulations; Mao 2018 HCT116 doubling; Shestov 2014 HCT116 glucose uptake; DeBerardinis/Hensley; Murphy 2023 growth | Growth rate vs nutrient supply; biomass composition; division/arrest coupling | Growth gates cycle entry; Gaglio network biomass-demand fractions computed (GLN2.3%, ARG32%, ASN13%, CYS43%, ILE100%, LEU30%, SER66%; incomplete 15-component reaction, arbitrary units); no measured HCT116 macromolecular composition or growth-coupled sink promoted |
| 3a Storage/turnover | Glycogen/intracellular stored carbon, release, death lysis | Blondeel 2025; Mao 2018; Lin 2014 HCT116 Bax-ko MRS; Lee 2018 xenograft lactate; find untreated parental HCT116 pool data | Delayed lactate appearance while glucose falls; intracellular pool time course; cell-free controls | Evidence matrix only; Lin engineered/treated autophagy relative changes, Blondeel late excess9.75 mM, Lee static tissue lactate; no stored-carbon model or lysis state |
| 3b Biomass/death exchange | Substrate release/consumption on death and ingestion | Plan death/ingestion notes; Mao 2018 anoxia survival/necrosis timing; Lin 2014 Bax-ko necrosis; HCT116 spheroid viability/lysis data to collect | Medium lactate/glucose after death/lysis; mass balance | Mao/Lin report death/necrosis timing but no medium metabolite release; internalized totals exist; stock molecular release on death zero; no calibrated death release |
| 4 Acidity/pH | Acid equivalents, buffer capacity, extracellular pH, CO2/bicarbonate | Swietach 2009 (`10.1074/jbc.M109.006478`); Hulikova 2011 (`10.1074/jbc.M111.219899`); Lee 2018 (`10.1038/s41416-018-0216-5`); Barnes 2020 (`10.1038/s41416-020-0777-y`); Hulikova & Swietach 2026 review (`10.1002/bies.70101`) | Paired pH/lactate time course, buffer titration; not fixed pH per lactate | Evidence matrix plus bicarbonate capacity formula check (10.1 mM/pH at 22 mM HCO3−, pHe7.4, pHi6.7); no paired medium pH/lactate/titration model; pH separate from lactate yield |
| 5 Regulation | Oxygen memory/adaptation, nutrient-stress signaling | Murphy et al. 2023; our WM793b/WM983b switch manifests; selected nutrient-stress primary papers after transport levers | Switch response times, recovery of rim/core/necrotic radii, held-out switch | `hypoxia_memory` + per-uptake hypoxic factor; single-memory fit still misses structural recovery; no extra timescale justified yet |
| 6 Observation models | Well-mixed, hanging drop, spheroid section, sampling/volume history | Mao et al.; Rousset et al.; Blondeel et al.; Murphy et al. | Reproduce sampled volume, section radii, medium replacement/evaporation; compare endpoints vs longitudinal | Audit recorded resolved/missing inputs (Mao geometry/sampling, Rousset drop/sensor assumptions, Blondeel schedule/late balance + protocol 200 µL/well/sealing/100 µL refresh → 585/3120/1950 nmol late amounts, Murphy readouts); snapshot readout utility `examples/tumor_biology/spheroid_readout.py` added with explicit equatorial/geometry/phase/death/oxygen assumptions and tests, but not validated against confocal sections and no biological mechanism promoted; per-figure measured volume/evaporation and calibrated Murphy engine readout pipeline still missing; Blondeel avg18.6 vs Schmid2.21 nmol/h per spheroid needs size/cell normalization |

## Integration sequence

1. **Preserve the coupled baseline.** Start from the same initial cells, medium
   and oxygen change in Python and on the native GPU. Combine saturable uptake,
   glycolysis, a separate conversion and hypoxia memory. Demand must exceed
   supply in at least one case. Check competition in a shared voxel. Check the
   oxygen response with and without memory and restart across the change.
2. **Retest membrane exchange.** Use Mao 2018 S1 and the existing Python references
   in `examples/metabolism/`. Document which transfer law, volume and area
   assumptions the implementation reproduces. Prove equilibrium, reverse flow,
   finite supply, nonnegativity, convergence and mass balance. Withhold any
   HCT116 parameter recommendation that fails the reserved comparison. Keep the
   original low-supply miss visible. Do not use that miss to veto a verified
   opt-in equation or to select a new rate.
3. **Verify the combined model.** Run the same baseline with the membrane
   enabled. Compare extracellular and intracellular amounts, consumption,
   product release, oxygen response and memory over time. Compare the old path
   with the option off. Break down any regression by disabling one interaction
   at a time. Track boundary inputs, samples and other external losses. Verify
   division and checkpoint continuity. Save the run command, precision, actual
   devices, time series and tests. Repeat this step after every addition.
4. **Extend the same experiment.** Select the next missing established
   interaction from the residuals. Prefer a feature that explains a discrepancy
   across more than one observable. Document and test compatible lactate
   exchange, respiration, growth demand and buffering as evidence allows.
   Include other levers from the roadmap in the same way. Keep mutually
   exclusive alternatives in separate runs. A numerical test cannot establish
   an unknown rate. Do not silently add a sink to close a balance or infer pH
   directly from lactate.

Before switching features, update the current todo, the feature map and the run
record. Include what is implemented, which interactions ran together, what
remains unverified and the next executable test. Keep open calibration questions
attached to their own assay. When the existing configuration already supports
the mechanism, demonstrate it in the joint case before adding native code.

## Cross-lever acceptance

- Carbon, oxygen and charge balances close within declared assay geometry and
  detection limits; missing sinks are named as unresolved rather than hidden.
- Each predictive claim has frozen calibration/held-out evidence, a simpler comparison,
  machine-readable manifest/results, tests, and a feature-map entry with
  omissions and next literature target.
- Engine outputs agree with the standalone Python calculation on the same inputs;
  hardware results record actual backend/devices and separate build, simulation
  and snapshot I/O timing.
