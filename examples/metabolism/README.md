# Nutrient uptake in human HCT116 cells

How much glucose does one cell remove from a known volume in an hour? The [example](model.yaml) puts one living HCT116 colorectal cancer cell in a closed, well-mixed volume of 2 nL. It starts with 1 mM glucose and 0.2 mM dissolved oxygen. Division, death, decay and supply are off. Each nutrient has an independent uptake curve.

## Change one parameter in Python

Run from the repository root with a [native backend](../../docs/user-guide.md#python-interface). Each simulation needs a fresh output directory.

```python
from dataclasses import replace
from physicell import Metabolism, Model

model = Model.from_yaml("examples/metabolism/model.yaml")
tumor = model.get_cell_type("HCT116")
glucose, oxygen = tumor.phenotype.metabolism.uptake

for name, maximum in [("multilayer", 4.272), ("monolayer", 5.4)]:
    tumor.configure(metabolism=Metabolism(uptake=[
        replace(glucose, max_rate=maximum), oxygen,
    ]))
    result = model.simulate(output_dir=f"output/metabolism/{name}", snapshots=True)
    final = result.final_snapshot
    print(name, final.simulation_time, final.substrate("glucose")[0],
          final.cell_column("metabolic_uptake_glucose")[0])
```

To run the bundled parameters from the command line, use a separate directory.

```sh
./project_gpu --validate examples/metabolism/model.yaml
./project_gpu examples/metabolism/model.yaml --snapshots on --run-dir output/metabolism/cli
```

The engine advances through the last scheduled time inclusively. A final step at 59.75 min advances the solution to 60 min. At a 0.25 min step, expect these approximate results.

| Glucose parameter source | Glucose left (mM) | Last glucose uptake (fmol/cell/min) | Oxygen left (mM) |
| --- | ---: | ---: | ---: |
| Multilayer | 0.8833 | 3.869 | 0.08681 |
| Monolayer | 0.8527 | 4.874 | 0.08681 |

Only the glucose maximum changes. Both runs use the same geometry. The oxygen result stays the same because these two uptake curves are independent.

## Inspect glucose over time

With the Python package installed, run the report on a directory that contains saved snapshots.

```sh
python examples/metabolism/glucose_report.py output/metabolism/cli --uptake-only > glucose.csv
```

Each row gives the amount of extracellular glucose in the entire mesh and the sum of the last-step uptake rates recorded for the cells in that snapshot. The script uses the saved glucose field and the `metabolic_uptake_glucose` column. Snapshot intervals can span many diffusion steps, so the last-step rate does not measure uptake across the interval.

Use `--uptake-only` for a closed run whose glucose changes only through metabolic uptake, like this example. It reports cumulative uptake as the initial amount minus the amount left. Omit the flag if glucose is supplied, decays, or can be released or removed by another process.

For a spheroid centered at the origin with a radius of 150 µm, add `--radius 150`. The report averages concentrations in the inner half of the radius for the core and the outer half for the rim, based on voxel centers. Pass `--center X Y Z` if the spheroid is offset. These are fixed regions throughout the run.

## What the numbers mean

[Mao et al., Figure 2 and Table 1](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006469) studied cultured human HCT116 cells. The two glucose estimates come from different experiments. The model file uses the multilayer estimate.

| Parameter | Value used here | Evidence |
| --- | ---: | --- |
| Maximum glucose uptake, multilayer | 4.272 fmol/cell/min | Estimated from glucose transport in multilayers |
| Maximum glucose uptake, monolayer | 5.4 fmol/cell/min | Fitted to monolayer depletion curves |
| Glucose half-saturation | 0.092 mM | Fitted in monolayer culture |
| Maximum oxygen uptake | 3.81 fmol/cell/min | Measured in monolayer culture |
| Oxygen half-saturation | 0.00133 mM | Assumed in the paper |

The paper reports rates in mol/cell/s. Multiply by 60 × 10¹⁵ to get fmol/cell/min. One mM in this voxel is 2,000 fmol. For a single cell the continuous solution satisfies `C0 − C + Km × ln(C0 / C) = max_rate × time / 2000` with concentrations in mM. The [tests](../../tests/test_metabolism.py) check this relation and limited supply.

The published calculation includes membrane transport and intracellular concentrations. This example evaluates the curve at the local extracellular concentration. The table above gives numerical checks for that approximation. The calculation does not predict ATP, lactate, pH, growth or a patient response.

## Where this approximation misses the measurements

Run `python examples/metabolism/monolayer.py` to repeat the [four-hour check](monolayer.py). It uses the monolayer maximum of 5.4 fmol/cell/min and a glucose half-saturation of 0.092 mM. The paper reports 95,000 cells per well in its fitting description and rounds that to 100,000 in the caption. The check uses 0.2 mL divided by 95,000 cells, or about 2.105 nL per cell. It holds cell count and volume constant and omits the serial 5 µL samples. Oxygen was abundant in the experiment and does not enter this calculation.

| Starting glucose (mM) | Approximate measured glucose at 4 h (mM) | Simulated glucose at 4 h (mM) |
| ---: | ---: | ---: |
| 0.10 | 0.07 | 0.00036 |
| 0.50 | 0.22 | 0.068 |
| 1.32 | 0.80 | 0.756 |

The middle column comes from reading the open diamond, open circle and filled square on the logarithmic axis in [Figure 2B](https://doi.org/10.1371/journal.pcbi.1006469.g002). These approximate means are from the series used in the original fit. They provide a check on transferring the parameters to a different equation. They do not provide independent validation.

**The curve consumes too much glucose at low supply.** Halving the timestep changes the 0.50 mM result by less than 0.0001 mM. That leaves a discrepancy of about 0.15 mM. Membrane transport, the assumed population and volume, and the effective kinetics need separate checks before using this example to make growth predictions.

## Membrane exchange

`examples/metabolism/membrane.py` now evaluates the explicit Mao S1 Eq. S8 law
`U = (kin*C_ex - kout*C_in)*V^(2/3)` (kin/kout in micron/min, 1 mM = 1e-3
fmol/micron^3) and retains a wrapper converting the original symmetric rate in
1/min through `K = rate * V^(1/3)`. With the representative 1.2 pL intracellular
compartment and `Km = 0.092 mM` fixed, fitting the 0.50 and 1.32 mM four-hour
points gives `max_rate = 5.33 fmol/cell/min` and the equivalent symmetric
conductance 7.85 min⁻¹; the excluded 0.10 mM condition is predicted at 0.0403
mM versus about 0.07 mM measured (direct extracellular curve 0.00037 mM).
Membrane resistance reduces but does not remove the low-supply over-consumption.
This remains a failed parameter transfer, not a reason to select a new rate.

The opt-in mechanism is implemented in the native engine through typed
`MembraneExchange` config, YAML validation, shared Kokkos exchange/consumption
solver, snapshots and rules. `coupled_switch.py --case membrane` adds the same
two-cell oxygen-switch benchmark with reversible glucose exchange and an
intracellular pool, frozen in `coupled_switch_freeze.json`; the Python reference
and native H200 run agree with closed external/pool/consumption balances and
checkpoint-resume continuity. Snapshots expose signed net `metabolic_uptake_*`,
`metabolic_consumption_*`, and `intracellular_*` columns. The optional
`lysis_release_fraction` on a membrane entry (default 0) releases that fraction
of the remaining intracellular pool at the next exchange after lysis entry or
before apoptotic removal and discards the rest; `ingestion_transfer_fraction` (default 1) sets the fraction
of a target cell's pool transferred to the ingesting cell. Tests cover necrosis
release, ingestion fractions, balance and restart, but no HCT116 fractions are
fitted because paired medium-metabolite/lysis data remain missing. Withholding a fitted HCT116 `kin`/`kout` recommendation still
requires the missing original replicates and plate/sampling/evaporation metadata.

### Assay medium events

`Model(..., medium_schedule=[MediumChange(...)])` / YAML `medium_schedule[]`
implements well-mixed medium replacement and evaporative concentration at
diffusion-step boundaries, matching the formulas in `assay_volume.py`
(`replace`: `(1-f)C + f C_fresh`; `evaporate`: `C/(1-f)`). It applies uniformly
to all voxels of the named field and saves its cursor in checkpoints. The
coupled benchmark includes `--case membrane_assay` with frozen reference fields
and budgets: 50% glucose replacement with 0.5 mM fresh medium at 1.25 min and
20% lactate evaporation at 1.5 min; native H200 and 1-vs-4 GPU runs match.
Sampling-only changes to a well-mixed concentration are a no-op and are handled
as bookkeeping in `assay_volume.py`. These events are explicit protocol inputs,
not fitted HCT116 rates; Blondeel/Mao missing volume, mixing, and evaporation
controls still limit biological attribution.

### Reconstruct the reported depth geometry and sampling

Run `python examples/metabolism/mao_2018_layered.py` with NumPy and SciPy. Mao et
al. Methods report 95,000 cells/well in 0.2 mL glucose-free medium without FCS,
serial 5 µL samples at 1, 2 and 4 h, four replicates and means ± SD in Figure 2B.
S1 Text resolves the medium in 1D; its 0.2 mL coarse-grid example has `NZB = 40`
layers of `164 µm` (`6.56 mm` depth), so each layer is exactly `5 µL` at a
`30.49 mm²` lateral area. That matches the serial sample volume; the monolayer
Table 1 values are `Vmax = 5.4 fmol/cell/min`, `Km = 0.092 mM`, `D = 0.05244 mm²/min`
and a `1.2 pL` representative cell. The script removes 5 µL proportionally at 1
and 2 h and tests a depth-averaged (`bulk`) versus top-layer reading.

| Observable / fit | 0.50 mM at 4 h | 1.32 mM at 4 h | Held-out 0.10 mM at 4 h |
| --- | ---: | ---: | ---: |
| Figure 2B mean (approximate) | 0.22 | 0.80 | 0.0687 ± 0.0025 (digitized) |
| Published parameters, bulk reading | 0.2226 | 0.7796 | 0.0411 |
| Published parameters, top-layer reading | 0.3323 | 1.0391 | — |
| Layered direct fit (0.50/1.32) | fit | fit | 0.0404 |
| Layered membrane fit (0.50/1.32) | fit | fit | 0.0426 |

The reported depth geometry with bulk sampling reproduces both calibration
endpoints using the published parameters; the direct fit is `Vmax = 4.972`,
`Km = 0.0698 mM`. A top-layer sample does not reproduce those endpoints. The
0.10 mM low-supply check still over-consumes by about `0.028 mM` (~11 digitized
SDs), and a membrane compartment does not resolve it. Original replicate
trajectories, plate brand/lateral area, meniscus, evaporation and sampling
depth/mixing remain unavailable. [Mao et al., Figure 2B and S1 Text](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006469)

## Observation/assay-model audit

[`examples/metabolism/observation.py`](observation.py) summarizes
`observation_evidence.csv` for Mao 2018, Rousset 2022, Blondeel 2025 and Murphy
2023. Resolved inputs: Mao depth geometry (6.56 mm, 30.49 mm², 5 µL layers) and
serial sampling; Rousset hanging-drop diameter/boundary/drop-volume and sensor
decay assumptions; Blondeel day/schedule, protocol working volume 200 µL/well in
96-well PrimeSurface ULA plates, semipermeable sealing membrane and 100 µL
partial-refresh residual; Murphy 5000 cells/well, 200 µL, days 3/7 replacement
and frozen equatorial section readouts. At 200 µL, Blondeel days 4–11 amounts are
585 nmol glucose loss, 3120 nmol lactate gain, 1170 nmol maximum glucose-only
lactate and 1950 nmol excess per spheroid. The days 4–11 average per-spheroid
lactate rate is 18.6 nmol/h, about 8.4× Schmid 2016's reported 2.21 nmol/h from
one 480 µm perfused HCT116-eGFP spheroid; Blondeel's spheroid size/viable-cell
integral is not reported here, so per-cell normalization is required. Missing inputs remain explicit: Mao
original replicate trajectories/plate mixing/evaporation; Rousset raw sensor
traces and changing drop shape; Blondeel whether Fig. 3b used exactly 200 µL/well
plus measured volume/evaporation/cell-free controls and viable-cell integral;
Murphy replicate radial sections/segmentation uncertainty; a snapshot-based
readout utility (`examples/tumor_biology/spheroid_readout.py`) now computes
outer, inhibited, necrotic and hypoxic radii with explicit assumptions, but it
is not yet calibrated against Murphy confocal sections. Calibrated brightfield tracking of S1/S2/S3
(`examples/tumor_biology/murphy_core_tracking.py`, Figure AA overlay mean abs
errors 2.01/0.92 px outer/core radius) finds S1 WM983b ts2.5 core radius
55.9->11.7 px with offset 1.15 outer radii at 49.3 h, S2 ts5.5 single-core max
offset 0.48 at 66.6 h then regrowth/recentering, and S3 WM164 near-loss at
23.7 h with offset 0.98 at 25.6 h (full-frame threshold range 0.73-0.99 across 0.04-0.06);
movies lack a scale bar and projection tracking cannot measure out-of-plane mass,
so no expulsion rate or engine state is promoted. The audit promotes no new
observation model or engine change.

## Storage/turnover and death-release evidence

[`examples/metabolism/turnover.py`](turnover.py) summarizes
`turnover_evidence.csv` (Lin 2014; Mao 2018; Blondeel 2025; Lee 2018). Lin 2014
used engineered HCT116 Bax-ko cells with autophagy/starvation and reported
minimal necrosis (vehicle 1.5 ± 0.1%; 24 h starved 3.0 ± 0.4%; 10/20 µM PI-103
4.6 ± 0.4% / 6.6 ± 0.4%) and reduced intracellular lactate/lactate excretion
(normalized/relative, reversible after recovery), not untreated parental cells
or lysis release. Mao 2018 measured HCT116 anoxia clonogenic survival and modeled
hypoxia tagging (0.15 µM O2, 24 h) plus 24 h death delay before cytolysis, with
spheroid core necrosis from day 5, but no metabolite release on lysis. Blondeel's
days 4–11 late lactate excess remains 15.60 mM gain vs 5.85 mM maximum from
concurrent glucose loss (9.75 mM excess; ≥20.4% water loss alone), and Lee 2018
reports static xenograft lactate 10.01 vs 6.6 µmol/g with assumed intracellular
fraction 0.6. No untreated HCT116 intracellular lactate/glycogen time course or
paired viability/lysis metabolite release exists, so no stored-carbon state or
death-release parameter is fitted or promoted.

## Biosynthesis/growth-demand evidence

[`examples/metabolism/biomass.py`](biomass.py) summarizes
`biomass_evidence.csv` and computes amino-acid biomass-demand fractions from the
Gaglio 2020 HCT116 control 13C-MFA network (`gaglio_2020_fluxes.csv`). The
Gaglio biomass reaction has 15 components (amino acids, R5P, MEETHF, CO2, DHAP,
AcCoA) and omits complex lipids/nucleotides; its units are unstated arbitrary
flux units. With biomass flux 0.00012153 (bounds 0–0.00075465), point biomass
demand is 2.3% of measured glutamine uptake, but 32.0% ARG, 13.0% ASN, 42.6% CYS,
100.1% ILE, 30.2% LEU and 66.4% SER; most uptake lower bounds are zero, so
intervals are wide. Moscardó García 2021 shows HCT116 growth predictions depend
on the biomass formulation, and Mao 2018 provides doubling times (~19 h
monolayer, ~22 h spheroid) but no macromolecular composition. No growth-coupled
biomass sink or rate is fitted or promoted to the engine.

## Respiration/ATP evidence and carbon–oxygen bound

[`examples/metabolism/respiration.py`](respiration.py) summarizes
`respiration_evidence.csv` (Mao 2018 O2 consumption 6.35 ± 0.42 × 10⁻¹⁷ mol/cell/s
= 228.6 fmol/cell/h; Grassian 21%/2% glucose-lactate fluxes; Barnes HCT116
glucose/lactate; Frezza 2011 hypoxia OCR; Russell 2017 Seahorse spheroid OCR/ECAR;
Gaglio 2020 OCR/ATP assays). A stoichiometric bound assumes all released lactate
comes from glucose: for Barnes (506 glucose, 995.6 lactate), 98.4% of glucose
carbon appears as lactate and residual glucose oxidation accounts for only 49.2
fmol O2/cell/h, leaving a 179.4 fmol/cell/h O2 gap (78% of Mao's O2 rate). For
Grassian 21% (302.2/498.6), residual glucose would require 317.4 O2 vs 228.6
available. Glutamine/fatty-acid oxidation, lactate recycling or assay differences
must supply the remainder. No ATP pool, P/O ratio or absolute ATP production rate
is measured, so no ATP coupling parameter is fitted or promoted; next data are
paired OCR + 13C-substrate oxidation + glucose/lactate exchange in the same assay.

## Acidity/pH evidence

[`examples/metabolism/acidity.py`](acidity.py) summarizes
`acidity_evidence.csv`, four primary human HCT116 studies. Swietach et al. 2009
(DOI `10.1074/jbc.M109.006478`) report HCT116 spheroid core pHi ≈ 6.3 / pHe ≈ 6.9
without CA9 and pHi ≈ 6.6 / pHe ≈ 6.6 with CA9. Hulikova et al. 2011
(`10.1074/jbc.M111.219899`) give HCT116 core-to-periphery pHi gradients
0.175–0.314 pH units depending on mobile buffer (CO2/HCO3− ≈ 30 mM Hepes
equivalent), cell radius 6.55 ± 0.14 µm, and line-range H+ flux at pHi 6.7 of
0.7–7.0 mM/min (HCT116 high among five lines). Lee et al. 2018
(`10.1038/s41416-018-0216-5`) report HCT116 xenograft median pHe 6.71 (CA9) vs
6.86 (EV), pHi ≈ 7.00 vs 6.99, and tumour lactate 10.01 vs 6.6 µmol/g. Barnes et
al. 2020 (`10.1038/s41416-020-0777-y`) measured medium pH 6.8 at 10 mM lactic
acid, with HCl pH 6.5 and sodium-lactate controls separating acidification from
lactate anion effects. The script checks the published bicarbonate buffer
capacity relation (10.1 mM/pH at 22 mM HCO3−, pHe 7.4, pHi 6.7). No paired
time-resolved HCT116 pH/lactate series with known medium buffer composition and
titration exists, so no pH field or acid-load parameter is fitted or promoted.

## Fatty-acid evidence

[`examples/metabolism/fatty_acids.py`](fatty_acids.py) summarizes
`fatty_acid_evidence.csv`, four primary human HCT116 studies. Lin et al. 2024
(DOI `10.1016/j.aca.2024.342511`) used 100 µM BSA-[U-13C16]palmitate in high-glucose
DMEM with dialyzed lipid-stripped FBS and found >90% medium palmitate depletion by
24 h, incorporation mainly into complex glycerol lipids, desaturation reduced by
SCD1 knockout, and minor TCA/β-oxidation scramble. Itzenhäuser et al. 2026
(`10.1111/jcmm.71393`) and Giudetti et al. 2026 (`10.1016/j.mcpro.2026.101554`)
report oleate/palmitate-associated lipid-droplet accumulation and survival in
HCT116, and Zaytseva et al. 2015 (`10.18632/oncotarget.3783`) report
FASN/etomoxir-dependent HCT116 respiration and fatty-acid oxidation. No study
reports an absolute HCT116 per-cell fatty-acid uptake or oxidation flux together
with medium volume, cell count and time, so no fatty-acid kinetics are fitted or
promoted to the engine. Next measurements: cell-normalized medium depletion with
volume/cell count, β-oxidation products versus stored lipids, and a second HCT116
nutrient/inhibitor condition.

## Glutamine evidence matrix

`examples/metabolism/glutamine_evidence.csv` consolidates five primary human
HCT116 studies alongside `glutamine.py`/`gaglio_2020_fluxes.csv` and
`hao_2016_hct116_glutamine.csv`: Gaglio 2020 control 13C-MFA ratios
(GLN/Glc 0.4867, GLN→GLU 0.9769, GLU export 0.1639, Lac/Glc 1.9752; units
unstated), Hao 2016 Fig. 7a (2 mM [U-13C5]glutamine 24 h: PIK3CA WT 76.8 and
mutant 97.4 fmol/cell/h; parental genotype mutant), Kandasamy 2021 (KRAS
mutant > WT relative 3H-glutamine uptake at 20 min), Umezaki 2026 (PIK3CA-MT
HCT116 intracellular glutamine increases with hypoxia+aspirin, reversed by
V-9302) and Frezza 2011 (intracellular glutamine increases at 1% O2). Only Hao
has absolute per-cell rates at one 2 mM concentration, so uptake max/Km and
glutamine/glutamate kinetics remain unidentifiable; no engine parameter is fitted
from these studies.

## Test lactate release

[exchange.py](exchange.py) compares glucose and lactate in several human HCT116 experiments. The first command uses only the Python standard library. The second requires a native backend and writes snapshots next to its CSV. Choose a fresh output stem for each native run.

```sh
python examples/metabolism/exchange.py
python examples/metabolism/exchange.py --simulate --output output/metabolism/native.csv
```

The optional [glycolysis setting](../../docs/settings-reference.md#glucose-dependent-lactate-release) releases lactate in proportion to the glucose a live cell receives after competition. A second cell can take up lactate in the next step. The following code reads both rates in fmol/cell/min.

```python
from examples.metabolism.exchange import flux_model

model = flux_model(hypoxic=False)
print(model.get_cell_type("HCT116").phenotype.metabolism.glycolysis)
frame = model.simulate(output_dir="output/metabolism/reference", snapshots=True).final_snapshot
print(frame.cell_column("metabolic_uptake_glucose"))
print(frame.cell_column("metabolic_release_lactate"))
```

### Independent untreated HCT116 and lactic-acid condition

[Barnes et al., Br J Cancer 2020](https://doi.org/10.1038/s41416-020-0777-y)
(PMC7188671, PMID 32152504) measured 24 h HCT116 cultures in 12-well plates
(1e5 cells/well, DMEM with 5.6 mM glucose, 2 mM glutamine, 10% FBS, 0 or 10 mM
lactic acid) by 1H NMR. Rates are reported in fmol/cell/h; Figure 3a-b bars and
error caps were digitized (means ± SEM, n=3):

| Condition | Glucose uptake (fmol/cell/h) | Lactate release (fmol/cell/h) | Lactate/glucose |
| --- | ---: | ---: | ---: |
| Untreated vehicle, 0 mM lactic acid | 506 ± 30 | 996 ± 58 | 1.97 |
| Vehicle, 10 mM lactic acid (pH 6.8) | 410 ± 45 | 1027 ± 58 | 2.51 |

The untreated ratio 1.97 agrees with Gaglio et al.'s HCT116 control ratio
(1.975) and exceeds the Grassian 21% ratio (1.65); using 1.65 with the measured
glucose predicts 835 fmol/cell/h lactate versus 996 observed. The 10 mM lactic
acid condition has persistent net lactate release, but 13C3-lactic acid enters
pyruvate M+3 and citrate M+2 (Fig. 4), and pH/sodium-lactate controls show that
acidosis rather than the lactate anion alone changes uptake. This is evidence
for bidirectional lactate handling and pH coupling, not an absolute lactate
import flux; no import kinetics are fitted from net release.

Run `python examples/metabolism/lactate_benchmark.py` to evaluate the frozen
held-out transfer. The manifest fixes Grassian 21% O2 (302.2/498.6 fmol/cell/h)
as calibration, Barnes untreated HCT116 as held out, Gaglio's ratio (1.975) as
a reserved diagnostic, and a 2-SEM tolerance from propagated experimental
variability. The proportional-yield baseline fits `yield = 1.650` and predicts
834.8 fmol/cell/h lactate against 996 ± 58 observed (residual -160.8; combined
SEM 75.8; tolerance 151.6; z = -2.12), so the held-out forecast **fails** and is
preserved. The reserved Gaglio ratio predicts 999.4 (residual +3.8), indicating
that assay-condition differences in yield are a real unresolved lever rather
than an integration error. Artifacts are written under
`output/tumor-biology/lactate/` (`freeze.json`, `results.json`).

The consolidated primary-source matrix is [`lactate_evidence.csv`](lactate_evidence.csv)
with loader/summary [`lactate_evidence.py`](lactate_evidence.py). It records the
Grassian 21%/2% fluxes, Barnes untreated and acidic-pH rates, Gaglio ratio,
Tidwell 2D/3D series, Blondeel 0–11 day concentrations, Saoub 21/1/0.1% oxygen
means, Schmid perfused-spheroid secretion, and Montal 2019/Don 2018 relative
13C3-lactate/MCT studies. No absolute HCT116 lactate-import/oxidation flux or
paired time-resolved pH/lactate buffer series is available, so no import or
pH mechanism is promoted.

### Where the rates come from

[Grassian et al., Tables S1 and S3](https://doi.org/10.1158/0008-5472.22404438.v1) estimated fluxes in parental HCT116 cells using isotope data. The tables summarize three replicates of a representative experiment. We use the glucose-to-glucose-6-phosphate and lactate export fluxes as the two endpoints of a configurable response.

| Oxygen in culture | Glucose uptake (fmol/cell/h) | Lactate release (fmol/cell/h) | Lactate per glucose (mol/mol) |
| --- | ---: | ---: | ---: |
| 21% | 302.2 | 498.6 | 1.650 |
| 2% | 752.4 | 1,416.0 | 1.882 |

The single-step check assumes these rates apply at the [tracer medium's 17.5 mM glucose](https://doi.org/10.1158/0008-5472.22404441.v1). It uses Mao's 0.092 mM half-saturation and sets the baseline maximum to `302.2 / 60 × (1 + 0.092 / 17.5)`. The low-oxygen multiplier is `752.4 / 302.2`. Each yield is the corresponding ratio in the table. These are **calibration checks**. The dissolved oxygen values of 0.2 and 0.02 mM, threshold of 0.05 mM and 60-minute induction and recovery times are illustrative. The cells start fully adapted to their assigned conditions. These two measurements cannot establish the time course of adaptation.

Two further comparisons test how those numbers transfer.

- [Gaglio et al., Additional file 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523077/) report fitted HCT116 control fluxes with a ratio of `1.0348 / 0.5239 = 1.975` (H55 and H53). The 21% reference gives 1.650.
- [Saoub et al., Figure 5C](https://pmc.ncbi.nlm.nih.gov/articles/PMC13185365/) show approximately 7.5 mM more extracellular lactate at 1% than at 21% oxygen after 24 h. Given their approximate glucose endpoints, a fixed 21% yield gives 4.78 mM. Transferring the 2% yield to 1% gives 6.48–6.73 mM for assumed starting glucose of 10–11.1 mM. The CSV also tests 0.1%. These are sensitivity calculations using the observed glucose, with common initial lactate and fixed volumes assumed.

### Can a four-day result predict day 11?

[Tidwell et al., Figure 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC9109327/) used low-glucose medium. From their [HCT116 data, Prism tables 49 and 50](https://doi.org/10.6084/m9.figshare.15121272.v2), the four-day monolayer lactate gain divided by glucose loss is 0.258 mol/mol. We compare group means of two readings per time point, converting glucose from mg/dL by dividing by 18.0156. With the **measured** glucose loss in their spheroids, the ratio predicts a lactate gain of 0.559 mM versus 0.520 mM observed. Several glucose values are near the [meter's lower limit](https://www.cescobio.com.tw/upload/userfiles/14593235851083695374.pdf). This comparison cannot establish a precise yield.

[Blondeel et al., Figure 3b](https://www.re-place.be/sites/default/files/Spheroid%20characterization.pdf#page=6) followed HCT116 spheroids in high-glucose medium without medium replacement. The observations below are approximate concentrations read from the plot. The [source workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41596-025-01150-y/MediaObjects/41596_2025_1150_MOESM7_ESM.xlsx) gives instrument signals and standards on the Figure 3 sheet, with no day-zero readings there. The CSV records visible standard deviations and leaves unresolved bars blank.

| Day | Observed glucose | Forecast glucose | Observed lactate | Lactate given observed glucose | Forecast lactate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 25.35 | 25.35 | 2.10 | 2.10 | 2.10 |
| 2 | 19.35 | 19.35 | 2.78 | 3.65 | 3.65 |
| 4 | 16.78 | 13.36 | 4.53 | 4.31 | 5.19 |
| 6 | 16.53 | 7.39 | 7.88 | 4.38 | 6.73 |
| 11 | 13.85 | ≈0 | 20.13 | 5.07 | 8.64 |

All concentrations are in mM. Both lactate columns use the 0.258 yield. The forecast fits the culture's glucose demand per volume from days 0 and 2, then holds that demand constant. The native run represents this aggregate demand with one equivalent cell in 2 nL. It cannot identify the actual viable cell count or per-cell rate. At the four observation times the native example checks agreement with the integrated equation to 0.001 mM. The substantial disagreement with the experiment remains.

**The late interval is the strongest check.** Between days 4 and 11, glucose falls 2.925 mM while lactate rises 15.60 mM. At fixed volume, converting all newly consumed glucose to two lactates each allows only 5.85 mM. Even an oxygen-dependent yield cannot close this gap. The entire 11-day interval gives a different result, 1.57 lactates per glucose, so a plausible endpoint can hide the failure. With the 21% Grassian ratio the day-11 estimate given measured glucose is 21.07 mM, yet day 4 is 16.25 mM.

This is an accounting check on the plotted means. If only water were lost, the amount `volume × (2 × glucose + lactate)` could not rise in this model. Explaining the late change that way would require at least 20.4% water loss. The [protocol](https://www.nature.com/articles/s41596-025-01150-y) recommends sealing the plate. The figure does not report actual volumes per well. Measured volumes, parallel cell-free controls and isotope tracing could distinguish concentration changes, delayed release of previously acquired carbon and production from another substrate. The comparison alone cannot identify a cause.

## Compare glucose transport in two spheroid sizes

Run the [radial transport benchmark](spheroid.py) and [size transfer check](spheroid_transfer.py) with NumPy and SciPy installed.

```sh
python examples/metabolism/spheroid.py
python -m examples.metabolism.spheroid_transfer
```

The scripts write `output/metabolism/spheroid-glucose.csv` and `output/metabolism/spheroid-transfer.csv`. They approximate the hanging drop as a sphere with a centered 285 or 453 µm spheroid. During perfusion, glucose at the outer boundary is 0.150 mM. The simulation then closes that boundary for two hours. It holds the volume at approximately 6.1 µL, read at flow stop from the representative trace in [Rousset et al., Figure 3b](https://pmc.ncbi.nlm.nih.gov/articles/PMC8803859/). The measured volume changes over time. The model spreads an estimated sensor sink of 0.00155 per minute through the medium using the two blank-drop fits in Table 1.

The uptake slope is 4.78 pL/cell/min from a first-order fit to 21 digitized means in [Mao et al., Figure 2B](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/). The fit uses the seven higher starting concentrations at 1, 2 and 4 h, 95,000 cells, 200 µL initially and removal of 5 µL per sample. For each interval, `Cend = Cstart × exp(−slope × cells × minutes / volume_pL)`. Both spheroids use the same slope, 1.2 pL cell volume and an assumed cell volume fraction of 0.5. Uniform diffusion uses 0.05244 mm²/min throughout. Regional diffusion uses the multilayer estimate of 0.001248 mm²/min in tissue.

| Diameter | Uniform decay (min⁻¹) | Regional decay (min⁻¹) | Sensor current fit (min⁻¹) |
| --- | ---: | ---: | ---: |
| 285 µm | 0.00471 | 0.00313 | 0.0110–0.0142 |
| 453 µm | 0.01182 | 0.00573 | 0.0497–0.0618 |

The simulated rate is `ln(amount at 0 / amount at 60 min) / 60`. The published ranges are the real parts of the negative decay coefficients for sensor current in [Rousset et al., Equation 19 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC8803859/). The current is an indirect measurement. Simulating total glucose in a fixed spherical drop omits the instrument's spatial response and the changing drop shape. The solver checks glucose conservation. Doubling the mesh from 64 to 128 shells per region changed medium concentrations by less than 0.00003 mM.

### Fit the smaller spheroids and predict the larger ones

The transfer check fits each small-drop sensor estimate separately. It changes one input at a time and carries the fitted value to the larger spheroid. Uptake slope and viable cell density enter as a product. This experiment cannot estimate them separately.

| Diffusion | Input varied | Fitted range | Predicted large-drop decay (min⁻¹) |
| --- | --- | ---: | ---: |
| Uniform | Uptake slope | 27.8–67.1 pL/cell/min | 0.0242–0.0288 |
| Uniform | Drop volume | 1.57–2.08 µL | 0.0335–0.0450 |
| Regional | Uptake slope | 381–1,438 pL/cell/min | 0.0221–0.0277 |
| Regional | Drop volume | 0.79–1.05 µL | 0.0278–0.0372 |

These extreme fits show how much each input would have to change under the approximation. All four ranges still fall below the larger-drop sensor estimates. A quantitative transfer test needs the drop volume history, viable biomass and a model of the sensor response before these fits can inform an uptake rate.

Assay bookkeeping utility `examples/metabolism/assay_volume.py` (3 tests) bounds Mao serial 5 µL sampling: removal alone leaves concentration unchanged while removing 7.5% of amount; zero-glucose replacement lowers concentration at most 7.3%; neither explains the 0.10 mM residual. Partial-refresh and evaporation helpers are explicit bookkeeping only.

`assay_volume.blondeel_volume_bound` shows Blondeel days4–11 fixed-volume lactate excess is 1950 nmol; the alternative water-loss scenario closes exactly with 20.39% total well water loss (40.77 µL from 200 µL over 7 days): mean 2.91%/day (5.82 µL/day linearly from 200 µL) or constant proportional loss 3.20%/day (6.41 µL on day 1, declining thereafter). Cell-free evaporation below this bound is required before attributing residual to storage/death or other substrates.

Storage-volume bound: fixed-volume Blondeel late excess (975 nmol glucose equivalents) at an assumed 500 µm spheroid diameter corresponds to ~14.9 M per spheroid volume (175.5 µg, 268% wet mass); at 1000 µm still 1.86 M and 33.5% wet mass. Size is unreported, so this is an explicit scenario bound. Acidity HEPES/bicarbonate sensitivity check: buffer-only model predicts 40/1 mM HEPES gradient ratio 0.328 with bicarbonate (0.025 without) versus observed 0.774; active H⁺ transport is required and no pH field is promoted.

Lin 2024 methods audit: 70% confluence, 100 µM BSA-palmitate/24 h, >90% depletion, but cell count, medium volume, plate format, and time course are omitted; `lin_depletion_flux_bound` shows what inputs are needed and is not a reported flux.

Remaining fatty-acid methods audit: Zaytseva 2015 reports 1.5e4 HCT116 cells/well in XF96 and XF Palmitate-BSA assay but no medium volume/concentration/time; Itzenhäuser 2026 reports 4.5e5 cells/well 6-well but no HCT116 supernatant FFA/TG or well volume; Giudetti 2026 reports 0.2 mM PA/OA/24 h but no depletion time course. No per-cell flux is available.

Respiration evidence includes Alderweireldt 2026 HCT116 spheroid Seahorse XF medium profiles (~48 spheroids/well, Matrigel, 10 mM glucose/2 mM glutamine/1 mM pyruvate combinations, 2DG/etomoxir/BPTES/UK5099); values are relative and unnormalized, with no absolute ATP/P/O or fatty-acid flux.

Biomass methods audit: Gaglio flux units arbitrary and biomass reaction incomplete; Moscardo Garcia formulations are model inputs (BOFdat used HeLa omics, no measured HCT116 composition); Mao has doubling/cell volume but no dry mass/composition; Shestov total glucose uptake mixes maintenance and growth. Absolute growth-coupled demand cannot be bounded; biomass remains a data gap.

Cross-lever audit (`cross_lever_balance.py`): Barnes residual oxygen gap179.4 fmol/cell/h requires fully oxidizing52% of Hao WT (41% mutant) or16% of Gaglio-scaled glutamine uptake; Grassian21 residual glucose alone exceeds Mao O2 max by88.8 fmol/cell/h. Glutamine/FAO/lactate recycling/biomass/assay sinks remain unresolved and no ATP/P/O is assumed.

Targeted Europe PMC search found no primary measured HCT116 macromolecular composition/dry-mass dataset; biomass absolute demand remains data-blocked.

Targeted Europe PMC search found no primary untreated HCT116 intracellular lactate/glycogen time course or paired medium-metabolite release after death/lysis; storage/turnover remains data-blocked.

GPMM Table S3 CO_HCT_116 diagnostic comparison (`examples/metabolism/gpmm_hct116.py`, frozen manifest `gpmm_hct116_freeze.json`): observed lactate/glucose1.2849 vs frozen yield1.6499 (err0.365) and stoich2.0 (0.715); glutamine/glucose0.2281 vs Gaglio0.4867 outside bounds; glutamate/glutamine0.0583 vs0.1639 outside bounds; glycine is net uptake -0.0273 per glutamine uptake, opposite release prediction. Processed single column lacks replicate/assay metadata; diagnostic-only, no engine promotion.

Independent eLife HCT116 ±serine 72 h comparison (`examples/metabolism/elife107123_hct116.py`, frozen manifest `elife107123_freeze.json`): +serine lactate/glucose 0.9283±0.2188 (n=3) and -serine 0.6350±0.0507; frozen model 1.6499 fails both 2-SD tolerances; stoich 2.0 errors are worse; model beats comparator but test fails; no refit/engine promotion.

ELife assay audit: treatment media low-glucose DMEM base supplemented to25mM glucose/0.4mM glycine ±400µM serine,10% dialyzed FBS, no pyruvate,40k cells/6-well2mL72h; YSI standard curves, cell-free blanks, AUC/volume/evaporation normalization. The ratio endpoint cancels common cell-count/volume/time/blank factors, so normalization cannot explain low0.928/0.635 ratios; fixed proportional yield transfer fails and is preserved.

Coupled established-process case (`coupled_switch.py`, freeze `coupled_switch_freeze.json`, tests `test_coupled_switch.py`): two HCT116 cells in one20,000µm³ voxel with finite glucose/glutamine, glucose->lactate, glutamine->glutamate, oxygen0.02→0.2mM switch at1min and hypoxia memory; independent Python reference frozen before native H200 GPU run. Native matches fields/fluxes/memory all four enabled/disabled cases, closes glucose/lactate/glutamine/glutamate budgets, reproduces supply-limited low-O2 and glucose depletion, and restart across the switch is exact; tests2 passed.

## Coupled metabolism checks

Run the physics checks from the repository root with a freshly built `project_gpu`,
the local Python API, NumPy, SciPy, PyYAML and pytest. On Phoenix the command uses
the package directory under the container's private scratch mount.

```bash
export PYTHONPATH="/tmp/opencode/pylibs:python:."
python3 -m pytest --require-gpu -q tests/test_coupled_switch.py tests/test_coupled_lysis.py tests/test_spatial_exchange.py
python3 -m examples.metabolism.spatial_exchange --output output/tumor-biology/spatial-coupled-review
```

The short oxygen-switch benchmark compares native snapshots with saved Python
predictions. It integrates measured cell rates, checks the medium balance and
tests restarts. The neighbor test places a donor and a living cell in the same
voxel. It separates ordinary outward transport from the single release at lysis,
accounts for the fraction lost from the tracked pool, and repeats with partial
medium replacements before and after a checkpoint. It checks uptake, consumption,
lactate output and glutamine conversion in the same trajectory.

The spatial comparison uses the glucose diffusivity, maximum monolayer rate,
half-saturation and medium depth described by [Mao et al., Fig. 2B, Table 1 and
supplement](https://doi.org/10.1371/journal.pcbi.1006469). A strip with ten cells
and 40 layers of 164 µm preserves the medium volume per cell of a 200 µL well with
95,000 cells. Depth is the x axis. The strip assumes lateral symmetry, a fixed
cell count and fixed medium volume. It omits the paper's serial withdrawals.
The other solutes use the glucose diffusivity as a numerical control. The oxygen
pulse and permeabilities are explicit test inputs. These comparisons do not
establish predictive accuracy for a cell line.

The continuous Python reference uses SciPy BDF. The native comparison uses
1/128 min steps and checks the four mobile fields in every layer at 1, 2 and
4 hours, the intracellular pool, oxygen and adaptation memory. The initial
1/8 min step missed the pool tolerance at high glucose. Refining to 1/64 min
reduced that error from 0.00635 to 0.00081 mM. The 1/128 min run also checks
the complete profiles against 0.002 mM. This numerical threshold is separate
from experimental variability.

| Initial glucose (mM) | Approximate paper mean at 4 h | Direct uptake | With membrane exchange |
| ---: | ---: | ---: | ---: |
| 0.10 | 0.0687 | 0.04287 | 0.06105 |
| 0.50 | 0.22 | 0.23137 | 0.30958 |
| 1.32 | 0.80 | 0.79668 | 0.87606 |

All endpoint values are depth averages in mM. The membrane case uses a 1,200 µm³
cell, zero initial intracellular glucose and equal inward and outward coefficients
of 83.4 µm/min. This choice improves the low-supply comparison and worsens both
higher concentrations. Keep it illustrative. These known endpoints cannot
serve as fresh validation after model selection.

For the oxygen perturbation at 0.50 mM, the membrane case finishes with 0.30697 mM
glucose and 0.33072 mM lactate. Disabling memory restores the constant-oxygen
endpoint of 0.30958 mM and 0.31414 mM respectively. Inspect the time series
and native and reference profiles in `results.json`. The change in lactate
checks interaction through the configured metabolic response. It does not
establish that the response strength is correct in a real assay.
