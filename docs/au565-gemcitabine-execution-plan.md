# Reproduce the AU565 gemcitabine response in PhysiCell

Close the gap between what Gross et al. measured and what PhysiCell
predicts for AU565. The finished example is one editable experiment YAML,
a reproducible comparison command, and a scorecard for the gemcitabine
panels of Figure 1 and the observed AU565 gemcitabine results in Figure 3.
The simulator must generate the dose response from exposure and cell
behavior. Feeding the measured phase durations back in at each dose can
diagnose the gap, but those runs cannot count as predictions.
[Gross et al., 2023](https://www.nature.com/articles/s41467-023-39122-z)

**Status. Reproduction remains open.** The experiment is executable.
The original simulator overgrows in vehicle and under treatment. A fit
to two untreated replicates brings the third 12 h growth estimate from
roughly 1.5× to 1.147× against 1.143× observed. At 95 h it gives 2.45×
against 3.51× and 82.6% S/G2 against 55.2%. These results are for the
`vehicle-fit` arm. The expanded network is a separate hypothesis.

### Saved-output diagnostic, December 2026

In the saved vehicle-fit replicate 1, the 12 h count is 1.137× versus
1.147× measured; at 95 h it is 2.481× versus 3.262×, with reporter S/G2
81.5% versus 55.7%. The comparison is in
`build/au565-current-diagnosis/vehicle-saved.png`. These archived outputs
predate version 2 case receipts; they are a diagnostic, not a newly
verified run. The earlier 1.495× result belongs to a different baseline.

For the same saved case, `scripts/au565/phase_diagnostics.py` finds 23,663
complete divisions among 111,758 lifetimes starting at or after dosing. Mean native
S is 32.05 h and post-S is 3.75 h; complete native S/G2 is 35.80 h. This
selection excludes unfinished cycles. The workbook mean of 22.40 h is a
different, not definitively matched cohort and combines S and G2; the
comparison is a lead, not proof of a particular replication mechanism.
For those complete cycles, synthesis begins 0.25 min after S entry and
the mean time from synthesis start to S exit is 32.04 h. The time is spent
after synthesis starts, but this alone does not distinguish limited fork
capacity, nucleotide supply, or the exit transition. At 95 h, 3,372 of
4,049 sampled live cells are natively in S, G2 or M (83.3%); the reporter
calls 81.5% S/G2. Reporter classification does not account for the high
simulated phase fraction in this saved case.
The input has an 11.03 billion bp template and 900 bp/min nominal fork
speed. Dividing this template by the 32.05 h mean S time and nominal speed
implies approximately 6,373 continuously productive forks. Across 191
post-dose snapshots, the mean active-fork count among S-phase cells ranges
from 4,223 to 8,944 (mean across snapshots 5,995). These are different
cohorts and averaging schemes, so their similarity is a consistency check,
not proof that nominal fork capacity is the limiting cause. Vary fork speed,
template size and origin licensing separately at fixed other inputs and
measure the per-cell copy rate and pool debits before selecting a correction.
The saved S-phase mean dCTP pool is nonzero and native replication-arrested
fraction is zero at dosing and 12, 24, 48 and 95 h. Neither excludes a
rate limitation in a different pool or other fork constraints.

On the local macOS host, the cached `physicell-sycl-cycle:local` Linux
container can load the saved SYCL executable and validate the saved model.
Set `PHYSICELL_SYCL_DEVICE=cpu` and `ONEAPI_DEVICE_SELECTOR=opencl:cpu` to
select its CPU: a reduced 64-cell, three-minute smoke run completed in
119.4 seconds. This executable predates the current source and this smoke
case does not reproduce the assay. A practical runtime and a current build
are still needed for matched interventions and the original full-well run;
keep V1 and downstream dose-response claims open until those run.

The first-frame image pairs are locally available. Using the existing Otsu
mask and 25–1,000 pixel area filter, a cutoff sweep on the same detected
nuclei gives plate-level S/G2 fractions of 0–2.2% at 0.90, 14.7–44.4% at
1.00, and 22.8–95.9% at 1.05. Run `scripts/au565/images.py` with
`--threshold 1.0 --threshold-sweep 0.9 0.95 1.05 1.1 1.2` to reproduce
the classification sweep. These are diagnostic thresholds, not a fitted
classifier. Confirm acquisition time against the experiment before
matching images to a dosing-time reference. Original masks, thresholds and
manual labels remain unavailable.

Use the [experiment file](../examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series)
to select the network. All arms use the same Kokkos executable. For the
first vehicle case, the inventory command enumerates 85 reactions, 114
species and 21 translation targets in `diagnostic`, and 109 reactions,
138 species and 59 translation targets in `expanded`. These are declared
records. The engine also performs transport, division, resource allocation,
fork transitions and cell death outside the reaction list.

## Rebuild the comparisons

Use the [population and duration release](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data)
and the [independent lineage release](https://github.com/meyer-lab/tHMM/tree/5efb3ea1d8c00733d34ff8bb80ca71772495c3e0/lineage).
Check out those revisions in `DrugResponseModel.jl` and `tHMM`. The
extractor verifies content digests before loading the authors' spreadsheet
reader. Install the optional analysis dependencies with
`python -m pip install -e '.[au565]'`. Use a fresh output directory.

```sh
export PYTHONPATH=python
spec='examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series'
python -m physicell validate "$spec" --arm expanded
python scripts/au565/inputs.py "$spec" --arm expanded --output build/expanded-inputs
python scripts/au565/compare.py \
  --population DrugResponseModel.jl/data/AU565_round1 \
  --durations DrugResponseModel.jl/data/CCDurations.xlsx \
  --thmm tHMM --output build/au565-reference
python scripts/au565/transfer.py build/au565-reference
```

The reference extraction runs without a simulator. To include predictions,
pass `--run` followed by the collected study directory or the individual
worker directories containing `study.json`. Supply the matched vehicles.
Run `transfer.py` on that output only when the 0 and 10 nM curves and
lineages cover all three replicates through 95 h. The transfer script
reports raw predictions and a separate hybrid predictor. The hybrid
adds the simulated dose effect to the other two observed vehicles.
Out-of-range predictions remain visible.

- `inputs.csv` lists resolved paths, evidence, source profiles and known
  units. `species.csv` and `reactions.csv` show state and reaction wiring.
  The full profile history is in `coverage.json`.
- `population.csv`, `predicted.csv` and `population-errors.csv` retain the
  experimental values, model predictions and frozen scoring rules separately.
  `field-ledger.csv` reconciles visible births, dividing mothers, other
  removals, entries and exits at every scheduled frame.
- `durations.csv` preserves workbook rows and flags inconsistent pairs.
  `lineages.csv` preserves the independent tracked families.
  `duration-errors.csv` compares the duration distributions separately.
  `lineage-errors.csv` is a diagnostic for 96 h studies.
- `transfer.csv` gives held-out predictions by time and replicate.
  `transfer-errors.csv` gives separate errors in growth, phase and
  competing first events. Death before first division and cumulative
  deaths among all descendants have different denominators and meanings.

For a first-frame image check, place the 12 vehicle pairs from
[IDR 0119](https://ftp.ebi.ac.uk/pub/databases/IDR/idr0119-gross-cellresponse/20210707-Globus/)
in one folder. Select plates AU00601, AU00701 and AU00801, well A3, fields
1 through 4, R and G channels at `00d00h00m`. Use
`python scripts/au565/images.py fields build/au565-images --area-px 25 1000 --threshold 1`.
These area and ratio settings are diagnostic. The automatic mask can
mistake dim background for nuclei. With `--mask-dir`, supply a label image
under each R filename with nuclei labeled 1 and usable ring pixels labeled 2.
The classifier and cutoff originally used by the authors remain unresolved.

## What the measurements can distinguish

In a closed field let `D` be the number of divisions, `E` the number of
G1 exits and `L1` and `L2` the deaths in the two phase bins. Even with
perfect phase calls, a pair of counts gives only
`ΔG1 = 2D − E − L1` and `ΔSG2 = E − D − L2`. One extra division, one
extra G1 exit and one extra G1 death leave both differences unchanged.
Field crossings, delayed corpse removal and reporter errors add further
ambiguity. This is why the benchmark keeps the movie, lineage, exposure
and molecular questions separate.

The best next measurement for **the drug branch** is paired intracellular
dFdCTP and dCTP in S-phase cells before and after refresh, with matched
vehicle and extracellular drug. The ratio distinguishes poor availability
of active analog relative to natural substrate from a weak cellular
response despite continued availability. An incorporation measurement
would then separate polymerase selectivity from responses to bound analog.
For **the untreated well**, the missing information is how far the cells
had progressed through their current phase at dosing.

## Mechanism and observation audit

The [expanded experiment](../examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series)
keeps the original `diagnostic` arm selectable. Its added profiles are
experiments in their own right. The numbers below are from matched CUDA
controls, with a 1,000-cell disk and seed 17 unless stated otherwise.
The smaller disk preserves nominal density and fluid depth. Its four
quadrants cover the disk. The full study uses four smaller fields.
Never pool the two sampling designs. Counts of all death events can
exceed the number of founders.

| ID | Change and evidence | State, consumer and readout | Disposition |
| --- | --- | --- | --- |
| R1 | Use the pinned Round 1 concentration table and count and phase columns. | Raw acquisition minutes, counts relative to first image, S/G2 percent. | Recovered 4,560 dose-replicate frames. Eight missing counts at 95.5 h and the 48 and 48.5 h gap remain in the reference. Exact author plot code unavailable. |
| R2 | Keep `CCDurations.xlsx` and the 36 tHMM spreadsheets separate. | First completed G1 and S/G2 pairs, time to first division or death and observed descendants. | 513, 208 and 128 positive, sum-consistent workbook pairs at 0, 5 and 10 nM. Mean S/G2 is 22.40, 34.48 and 38.68 h. The tHMM counts are 251, 166 and 143. Exact Fig. 3 linkage remains blocked. |
| R2a | Compare the original [image analysis](https://www.nature.com/articles/s41467-023-39122-z#Sec2) to the 12 A3 starting fields. | Red masks, green nuclear mean divided by the surrounding five-pixel ring mean. High ratios indicate G1. | The trained Ilastik masks, manual thresholds and original track exclusions are missing. Automated masks give threshold-sensitive density estimates. |
| V1a | Vary `protocol.positions` ages in minutes and pools in fmol. Keep position, age, copied DNA and nucleotide reserve linked. | [Plating](../python/physicell/founders.py) initializes the existing cell state. [Observation](../python/physicell/well_observations.py) selects the retained IDs and generations. | The ARC plate matches the archived 25,000-cell input byte for byte. Synthetic starting ages and the inherited molecular state remain unverified. |
| V1b | Change the HDHB export coefficients in 1/min and restrict cyclin A production to S. | Reporter translocation, nuclear and cytoplasmic volumes, native phase and sampled classification. | The original reporter called 2,182 of 2,188 cells S/G2 while 1,069 were past G1 in seed 17. The fitted reporter improves early calls but fails later. |
| V1c | Block the contact or traction input to CCND1 separately. Compare [contact-sensitive chemistry](settings-reference.md#contact-sensitive-chemistry) with its ordinary setting. | Membrane contacts and traction in pN affect transcription, cyclin D, Rb, E2F and origin firing. | Removing contact inhibition raised mean CCND1 transcript by 46%. At full scale 12 h growth changed from 1.495× to 1.491×. These tests do not exclude other shape effects. |
| V1d | Replace direct mitogen control with effective HER2–HER3, AKT and ERK branches. | ATP-dependent activation controls CCND1 and p27. The existing replication program owns entry into S. | Hypothesis motivated by [HER2 signaling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3865056/). Adaptor cascades and clone-specific activity remain unresolved. |
| V1e | Use the independent ploidy estimate and change the fork speed in bp/min. | [Fork progression](../src/simulation/cell/replication/forks/progress.h) charges the four dNTP pools. | A larger template alone reduced seed 17 growth to 1.349× at 12 h. Halving all three clocks with the original template gave 1.493×. Neither explains 1.147× observed. |
| V1f | Vary inherited CDC6 and CDT1 production, geminin binding and MCM loading. | [Licensing](../src/simulation/cell/replication/origins/licensing.h) and [first initiation](../src/simulation/population/phenotype/replication/advance.h) control entry. | The standard deviation of native G1 in dividing first daughters rose from 0.40 to 2.44 h with shared expression variation. The workbook gives 7.38 h. The clone's inheritance distribution remains unknown. |
| V1g | Track uptake, oxygen, glucose, lactate, ATP recharging, precursor transfer and biomass production. | Finite transport and the shared translation budget limit growth. Division partitions pools and reinitializes the cell cycle. | Material ledgers check accounting. Fill volume, medium composition, gas exchange, secretion and spatial gradients lack matched measurements. |
| T1a | Change medium replacement, washed cells, free drug, binding partner, complex formation and extracellular conversion. | `well_fluid` and the membrane solver exchange fmol with an eight-layer bath. The assay reads free nM. | The baseline 10 nM well retained 9.40 nM free drug at 95 h. Binding rates in the expanded arm are synthetic. Medium deamination defaults to zero in that arm. |
| T1b | Block uptake, activation, deamination, outward transfer and excision separately in `au565-route-controls`. | Track parent, dFdCMP, dFdCDP, dFdCTP, RNR adduct and DNA analog. | In 64-cell pulse wells, entry and activation blocks both removed triphosphate. Only the latter retained parent. Both gave 149 live cells at 12 h, as did the ordinary pulse. |
| T1c | Add 1,000 nM deoxycytidine as an explicit challenge. Vary the two membrane substrates and dCK competition. | dC salvage to dCMP and dCDP, dCTP feedback and ATP use affect active drug. | At 5 nM in the metabolism screen, added dC reduced mean dFdCTP from 4.70 × 10⁻⁵ to 6.05 × 10⁻⁶ fmol per resident cell at 12 h. [Competition evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC6602533/) comes from another system. |
| T1d | Replace the terminal clearance sink with explicit CDA, DCTD and NT5C activities, [dFdU transport](https://pmc.ncbi.nlm.nih.gov/articles/PMC3144579/) and [fluorinated uridine nucleotides](https://pmc.ncbi.nlm.nih.gov/articles/PMC5980516/). | dFdU can leave and re-enter. dFdUMP inhibits effective thymidine supply. The drug inventory includes exported and bound product. | The outputs distinguish pool accumulation, export, and withdrawal. dFdUTP incorporation and individual thymidylate reactions remain unresolved. |
| T2a | Compare equal apparent Km, the [purified polymerase ratio](https://pubmed.ncbi.nlm.nih.gov/1718594/), and zero analog turnover. | [Catalytic competition](../src/simulation/cell/replication/forks/polymerase.h) selects natural versus analog incorporation. | At 5 nM the peak mean number of blocked forks in S over 12 h fell from 539 to 252. Zero turnover retained active drug but eliminated DNA analog, blocked forks and deaths. |
| T2b | Separate stalling, excision, restart, dormant origins, bypass, handoff, repriming, reversal, gap filling and break repair. | Existing fork, lesion and chromatin state transfers through division. ATM/ATR, CHK1/CHK2 and cyclin B–CDK1 influence checkpoint release. | Disabling the handoff delay changed total deaths from 931 to 930 in the polymerase comparison. No AU565 fork residence times or repair capacities are known here. |
| T2c | Charge synthesis of both pro-death and protective proteins to ATP and amino acids. Include checkpoint and repair proteins in a separate profile. | BH3, BCL2, BAX, mitochondrial release, Apaf, caspases and XIAP determine death. | On the original cycle settings, seven-protein renewal raised total 5 nM deaths from 32 to 644. The two vehicles ended with 16,636 and 16,644 live cells and no deaths. Production rates remain synthetic. |
| T2d | Test the limiting case of no p53-driven p21 or BH3 production given [AU565 TP53 R175H](https://www.cellosaurus.org/CVCL_1074). | Vary the p21 and BH3 translation requests independently. | With the growth and repair profiles, p21 loss alone left 1,742 total deaths at 5 nM. BH3 loss removed all deaths. Actual residual transactivation is unknown. |
| T2e | Test a distinct [JUN–BIM hypothesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC5228527/). Change the trigger from ordinary stalls to breaks. | Phosphorylated JUN promotes BIM. Free BIM recruits mitochondrial BAX while BCL2 competes for it. | The first hypothesis killed 686 cells strictly before dosing. The second eliminated pre-dose deaths. With that pathway off, 5 nM gave 2.54× at 95 h but zero deaths and 95% S/G2. The count alone would mask the failure. |
| M1 | Use pulse, washout, re-dose, inventory, flux, timing, division and restart checks. | Compare drug at the cells, signed exchanges, sinks and DNA-bound drug separately from cumulative reaction extents. | The 64-cell 10 nM pulse fell to 0.00249 nM after wash while retaining DNA analog. Analytical balances test the software. Identifying the operative AU565 mechanism needs independent measurements. |

## What the calibration can establish

Fit the untreated well before fitting a drug effect. Keep the original
simulation and its scorecard intact. Report calibrated candidates separately.
All curves were visible during development. The tests below estimate
transfer within the release. They cannot establish prospective accuracy.

1. For each of three folds, withhold a complete replicate and every 10 nM
   observation. Predict that replicate's 10 nM curve. Compare interpolation
   on log dose between 5 and 30 nM with a Hill curve that shares its midpoint
   and slope across time for each observable. Give each replicate one vote.
   Score mean absolute error through 95 h, the last common count sample.
   Score cumulative first division and death separately on the independent
   lineage release. A population fit cannot establish the fate of a cell.
2. Screen the untreated mechanism with the same CUDA executable and seed 17.
   Keep plating density and fluid depth fixed in a 1,000-cell disk. For this
   screen only, observe the entire disk. Compare the existing profile, the
   template change, S-specific cyclin A production, reduced cyclin E reporter
   export, and their combination. Under that combination cross fork speeds
   of 750, 900, 1,050 and 1,200 bp/min with MCM loading capacities of
   1, 1.5 and 2 times 10⁻⁷ fmol/min. These bounds are numerical probes.
   They are not measurements of AU565 kinetics.
3. Rank the 16 candidates against the **vehicle only** in replicates 1 and 2.
   Sum mean absolute errors divided by the two training wells' mean absolute
   difference, separately for growth and S/G2 over 0–12 and 0–95 h. Check
   the selected candidate against replicate 3 with the original 25,000 cells,
   four fields and seed 53. Keep the source profiles and all results,
   including any deterioration after transfer. No 10 nM result selects the
   settings. A fit does not change the original validation criteria.

The second fit uses the expanded network. Hold the carrier and damage
pathways fixed while calibrating the control. Test three starting replicase
amounts (2, 3 and 4 times 10⁻⁵ fmol), each with a matching synthesis request
of one starting pool per 2,400 min. Cross these with licensing log standard
deviations of 0.35 and 0.75. Keep the inherited correlation at 0.6.
The first amount supports about 12,000 simultaneous catalytic sites, near
the configured cap on active forks. The other amounts test spare capacity.
Rank by the same four population errors plus the Wasserstein distance in
hours for each of the two first-daughter duration distributions divided
by its observed standard deviation. Use the first two tHMM replicates
for the duration diagnostic. Native durations and reporter durations
are distinct. Keep their errors separate.

After freezing the control, vary the effective first phosphorylation
coefficient (0.05, 0.1, 0.2 per mM per min) and the maximal BIM production
request (0.5, 1.5, 5 times 10⁻⁶ fmol/min). The numerical grid separates
activation from the subsequent death decision. Use only the first two
5 nM replicates to select a combination. Use the same population errors,
the two distances for reporter-classified daughters, and mean absolute
error in observed deaths per starting cell over 0.5–95.5 h divided by
the reference mean at 95.5 h. A candidate with no eligible cycles cannot
win. Preserve every result. Test the selected settings on vehicle, 5 and
10 nM in the 25,000-cell geometry without additional changes.

## What counts as closing the gap

| ID | Claim and quantity | Reference and pass condition |
| --- | --- | --- |
| R1 | Recover the experimental reference. For each dose and biological replicate, keep the acquisition time, count relative to first image and S/G2 percentage. | Rebuild the gemcitabine curves in Fig. 1D/E from the released tables. Validate the dose mapping, units, missingness and plotted aggregation before scoring the simulator. |
| R2 | Recover the lineage reference. Track the first-image cells and their descendants using the published inclusion and event rules. | Recover the observed G1 and S/G2 distributions and cumulative deaths in Fig. 3F–H, the gemcitabine and vehicle pairs in Fig. 3I, and the corresponding observed summaries in Fig. 3A. Verify dose, field and lineage identity. Mark any panel with incomplete provenance as blocked. |
| V1 | Reproduce untreated growth and phase composition. Compare the four sampled fields starting at the first post-exchange image. | Pass both 0–12 h readouts and show the event or measurement that accounted for the previous overgrowth. A matching endpoint with the wrong division or visibility history leaves the causal diagnosis open. |
| T1 | Reproduce the population dose response. Compare growth and S/G2 time series and the difference from matched vehicle at each dose. | Score 0–12 h, the 48 h refresh and next measured frame, and the final common sample separately. Require agreement on both outputs and their dose effects. Include every available replicate and preserve the acquisition mask. |
| T2 | Reproduce the shift from phase delay to death. Measure G1 and S/G2 in the published eligible cohort and use the paper's starting-cell denominator for cumulative deaths. | Require phase distributions, cumulative observed deaths, and the paired duration analysis to satisfy the frozen scorecard where reference data are available. Report the share of tracked lineages with complete durations alongside those distributions. |
| M1 | Show a working explanation for any molecular claim. Separate exposure, entry, activation, and DNA persistence in the model. | Require a matched intervention, an intermediate pool or event that distinguishes the explanation, and a downstream phenotype. Record which conclusions are supported by AU565 data and which remain model predictions. |

For each population curve, define the same-time mean of available biological
replicates as the reference. Use the largest single-replicate error against
the mean of the other replicates as a provisional tolerance, separately
for each dose, readout and window. Apply the same metric to the simulator
mean. Score replicate and simulation errors on the same eligible frames.
Use mean absolute error on common frames for windows, and absolute
error for anchor times. Use fold-change units for growth and percentage
points for S/G2. Subtract the same replicate's vehicle at each time to
score dose effects, in both the reference and predictions. Derive these
tolerances before scoring revised simulator
outputs. With three replicates this is a descriptive benchmark, with
limited precision. Keep the three observations and simulation seeds visible
in the result. A window without at least two observed replicates stays
unscored quantitatively.

For lineage, compute the first Wasserstein distance between empirical
duration distributions in hours, absolute error in deaths per starting cell, and
absolute error in the paired-duration correlation. Use the same
leave-one-replicate-out tolerance where biological replicate IDs are
recoverable. With a pooled reference, report the published summary and
prediction side by side and mark the replicate-level check blocked. Record
any fallback reference and its cohort separately. Use the shifts in
reported S/G2 durations from **22.3 h** in vehicle to **34.5 h** at **5 nM**
and **38 h** at **10 nM**, and the observed deaths per starting cell
of **0.14** and **0.41** at 5 and 10 nM, as checks on what was extracted
and as diagnostics for the corresponding predictions.
[Figure 3 and accompanying results](https://www.nature.com/articles/s41467-023-39122-z#Fig3)

## 1. Build the reference before changing the simulator

Use the pinned authors' release at
`377638d2adde53065f995255a8636bd17b1a6cf4`. Under
`data/AU565_round1/`, read `concentrations.csv`,
`Gemcitabine{1,2,3}_pop.csv` for relative counts, and
`Gemcitabine{1,2,3}.csv` for percent S/G2. Verify the mapping against
the authors' Julia importer and the numeric ranges. One release readme
reverses the CSV descriptions. There are 190 timestamp rows per file,
ending at 95.5 h, and eight missing count values in replicate 2. Preserve
missing values and omitted times. The panel generator uses these source
tables and the paper's plotting definitions. The paper's source workbook
lists no figure script for either Figure 1 or Figure 3.
[Data and code availability](https://www.nature.com/articles/s41467-023-39122-z#data-availability)

Audit the Figure 3 data from Synapse `syn51239569`. The separately cited
duration workbook `syn51359623` contains untreated first-complete cycles.
Treat the 2022 AU565 lineage release and its local interval extraction as
a candidate source for treated tracks. Verify that well, imaging location,
lineage exclusions, cycle definition and arithmetic recover the 2023
summaries before using it as the exact Figure 3 reference. Record unresolved
correspondence explicitly and use those tracks as an external diagnostic
when appropriate. Use IDR `idr0119` for the fixed image subset used to
check the reporter.
[2023 data release](https://www.nature.com/articles/s41467-023-39122-z#data-availability) ·
[2022 lineage release](https://qcb.ucla.edu/wp-content/uploads/sites/14/2022/11/meyer4.pdf)

Use the local sources under `build/au565-prediction/` to start. The
first deliverable is a small extractor and plotter with pinned inputs,
exact commands, input digests, and reference CSVs keyed by dose,
replicate, time, and lineage or field where available. Rebuilding those
tables and plots from the pinned inputs must require no native run.

## 2. Find the first failure in the untreated well

Use the saved 25,000-cell rerun under `build/au565-rerun-YXkRtL5j/`.
In replicate 1 at 12 h, the mixed-phase vehicle predicted **1.495×**
growth versus **1.147×** observed. The paired 10 nM well predicted
**1.491×** versus **1.132×**. At dosing, 1,069 of 2,188 sampled wash
survivors were outside native G1, while the reporter called 2,182
S/G2. These are separate failures on the same starting population.
The all-G1 run at the same positions gave **1.00×** growth at 12 h,
so founder history matters and the available controls bracket the
reference without explaining it.

1. **Fix the time-zero comparison.** Bring the archived mixed-phase
   plate into the normal study YAML, keeping its checksum and its joint
   phase, age, copied DNA and initial pools. Label the plate a synthetic
   reconstruction. Use the first post-exchange image for the count
   denominator. Reconcile fields against the native wash receipt using
   cell ID and generation. Check sham exchange, known losses, and
   restart at the exchange. Capture the post-exchange optical state
   directly if removing cells changes visibility. The comparison
   policy must leave the native trajectory intact.
2. **Verify what the reporter counts.** On a fixed subset of raw images,
   reproduce nuclear masks, the background-excluded five-pixel ring,
   and the authors' classification direction. Report phase calls,
   invalid or ambiguous calls, counts and discrepancies by field.
   Use the same classifier for matched predictions and retain the
   native phase series for diagnosis. Keep threshold evidence independent
   of the final cell-count and phase score.
3. **Locate the source of excess growth.** Account for count changes through
   births, deaths, entries, exits, and changes in detection. Split
   first divisions by phase and time in phase at dosing. Compare
   newborn and sister timing separately from the founders. Use the
   current [lineage reader](../python/physicell/lineage.py) and the
   existing interval replay as a reduced reference. A divergence
   that disappears when replaying the observed transitions points to
   starting state or transition rules. A divergence that persists
   points to cohort, tracking or observation rules. Use the smallest
   matching record and hold all unrelated settings fixed.

The output of this step is a field-level before/after comparison and
an event ledger identifying the first divergence. Change the setting,
measurement or existing state owner that the evidence implicates.
If the required observed events cannot be recovered, record the
blocker and leave V1 open.

## 3. Make the exposure-driven prediction

Use matched vehicle, 5 nM and 10 nM cases. Compare the existing
mechanistic prediction with the observed phase durations and deaths.
Use the authors' phase-rate model or the local observed-interval
replay as a diagnostic baseline. Label its use of measured outcomes.
A match in a replay establishes what the observed timing can explain.

| If the first miss is in | Run this distinguishing check | Change only if the check isolates a gap |
| --- | --- | --- |
| Drug present at the cells | Trace the pre-dose, dose and refresh bath receipts and the free field in nM at the sampled cells. Compare an exposure-only control with the complete well. | Correct schedule, bath accounting or field transport. Keep unmeasured volume and free fraction visible. |
| Entry versus activation or clearance | Block entry, activation, inactivation, and efflux in separate arms. Blocking entry removes intracellular parent from exposure. Blocking activation preserves entry but lowers active metabolite. Follow the inactivated products and outward flux in the other arms. | Correct profile wiring or transport behavior. Track shared bath and cell molar amounts, rate in fmol/min, and export or sink receipts. |
| Persistence versus repair | Use a matched pulse and washout to separate bath clearance, intracellular parent and phosphates, nucleotide depletion and DNA-bound analog. Follow stalled, recovered and collapsed forks through division or death. | Correct the transition or add the missing distinction at the owning chemistry, replication or fate type. Check the drug and nucleotide inventories, timestep sensitivity, and relevant partition or restart behavior. |
| Prolonged phase versus death | Compare first-complete-cycle durations, cumulative observed deaths and the eligible lineage counts by dose. Trace whether a cell was killed, left the field, or reached the end of observation. | Fix the observation or fate path implicated by the first event. Keep incomplete tracks out of the complete-cycle panel and account for them in its eligibility report. |

The [pilot compound profile](../examples/flat_well/profiles/pilot/experiment.yaml#gemcitabine)
already provides phosphorylated forms, deamination, a clearance sink and RNR
inhibition. The [named carriers](../examples/flat_well/profiles/pilot/experiment.yaml#carrier-controls)
passed a CUDA control for independent inhibition, shared mass balance and
washout with synthetic inputs. The remaining question is which linked paths
explain the measured dose response. Keep unknown AU565 capacities, pools
and rates explicit. Assign an evidence source and units to each value used.
Use an intermediate measurement such as free drug, intracellular
phosphates or DNA-bound analog to distinguish explanations that give the
same endpoint. The calibration above is separate from this attribution test.

Keep the C++ change reusable if one is needed. Exercise YAML and Python
with the same executable, a disabled case and a matched change. Place
persistent state in its existing owner or a dedicated owning type, use
host-packed parameters and test affected division, removal and restart
paths. Check device cost against the same workload.
[Engine ownership](engine-architecture.md#ownership-and-execution)

## 4. Run the published design and score it

The intended assay has 25,000 plated cells per well, 24 h before dosing,
four sampled fields, 30-minute nominal cadence, and a refresh 48 h after
dosing in vehicle and treated wells. The eight doses are 0, 0.25, 1, 2.5,
5, 10, 30 and 100 nM. Retain all three biological replicates in the
experimental comparison. Simulation seeds measure stochastic variation.
Report any available replicate-specific inputs separately. Use vehicle,
5 and 10 nM for diagnosis. Freeze the settings and score all doses. The
other dose curves were already published and inspected, so report them
as a frozen comparison rather than a blind holdout.
[Experimental methods](https://www.nature.com/articles/s41467-023-39122-z)

Current CLI entry points for validation and the existing pilot arm:

```sh
spec='examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series'
revision=$(git rev-parse --short HEAD)
PYTHONPATH=python python -m physicell validate "$spec" --arm pilot
PYTHONPATH=python python -m physicell run "$spec" build/au565-reproduction/pilot \
  --arm pilot --capacity 4096 --executable ./project_gpu \
  --backend cuda --revision "$revision" --diagnostic
```

Add a named three-dose diagnostic arm in the same file. Use the reduced
arm to check wiring and the first 12 h at full geometry to check early
divergence. Then run the full-scale trio through refresh. Only advance to
all 24 full-size cases once the trio passes the agreed population and
lineage gates and preflight budgets late-run capacity, device memory,
runtime and scratch. Check a restart at refresh and any changed native
operation on CUDA and the available SYCL backend. Keep ordinary output
to well and field summaries plus the lineage and molecular traces that
support a declared comparison. Publish exact commands, the resolved
YAML and executable identity, the reference and predicted tables,
overlays, and a pass, fail or blocked result for R1–T2 and M1.

## Terms that change the work

| Term | What it means here | What to ask for |
| --- | --- | --- |
| Validation benchmark | A specified experiment, comparison metrics and error information against which the model is judged. | Produce the Figure 1 and 3 scorecard before modifying the model. [Oberkampf and Trucano](https://www.sciencedirect.com/science/article/abs/pii/S0029549307003548) |
| Observation model | A mapping from latent cell state to what the instrument detects and classifies. | Apply the microscopy and segmentation rules to simulated state and retain native events for diagnosis. [Auger-Méthé et al.](https://esajournals.onlinelibrary.wiley.com/doi/full/10.1002/ecm.1470) |
| Estimand | The quantity of interest with its population, outcome, handling of intervening events and summary rule. | State the denominator and eligibility for each count, phase duration and death measure. [ICH E9(R1)](https://www.fda.gov/media/108698/download#page=7) |
| Computational reproducibility | Obtaining consistent results from the same data, code and analysis. | Pin and rebuild the observed reference tables before comparing PhysiCell. [National Academies](https://www.nationalacademies.org/read/25303/chapter/7) |
| Censoring | Follow-up for an event ends while its eventual time remains unknown. | Separate end of movie or tracking loss from observed death and carry the original complete-cycle selection into Figure 3. [Kaplan and Meier](https://jhanley.biostat.mcgill.ca/bios601/SurvivalAnalysis/KaplanMeier1958.pdf#page=2) |
| Lineage dependence | Outcomes in related cells can be associated across a pedigree. | Compare sisters with unrelated contemporaries to test whether daughter history matters. [Mohammadi et al.](https://qcb.ucla.edu/wp-content/uploads/sites/14/2022/11/meyer4.pdf) |
| Identifiability | Whether the available measurements can distinguish model parameters or combinations of them. | Name the intermediate measurement that separates two candidate explanations for the same phase shift. [Raue et al.](https://www.jeti.uni-freiburg.de/papers/Raue_Bioinformatics_printed_1923.pdf#page=6) |
| Selection bias in performance evaluation | Reusing results that helped choose the model can make its performance look better than it is. | Freeze settings and record which dose results informed model choices before scoring the full series. [Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) |

**Computational fluid dynamics** supplies the validation benchmark and
the distinction between solver verification and agreement with a physical
experiment. Here, the starting state and the observation process need
more reconstruction than a purpose-built benchmark provides.
[Oberkampf and Trucano](https://www.sciencedirect.com/science/article/abs/pii/S0029549307003548)

**Ecological population studies** distinguish underlying population
change from detection and sampling. Borrow the observation model. An
imaged cell can divide, stay alive outside the field, or leave a track
because of segmentation, so the microscopy measurement has its own
lineage rules. [Auger-Méthé et al.](https://esajournals.onlinelibrary.wiley.com/doi/full/10.1002/ecm.1470)

The overlooked design decision is the unit of replication. Fields and
related cells are nested within a biological replicate. They provide
diagnostic detail, while the replicate is the unit for the population
tolerance. Molecular attribution also needs evidence beyond a cumulative
count, even if the full scorecard passes.
