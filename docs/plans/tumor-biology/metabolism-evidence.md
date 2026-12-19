# Evidence for HCT116 metabolism

## Decision

Use untreated HCT116 cultures as the reference for the first metabolism model. Use measured glucose depletion to calibrate net exchange with the medium. First reproduce the published calculation and document the extracellular and intracellular concentrations it uses. The current extracellular uptake curve remains a numerical baseline. Treat membrane transport and intracellular consumption as separate physical processes. Estimate them separately only when the data resolve both.

## Measurements and their roles

| Study | Measurement and conditions | Role and limits |
| --- | --- | --- |
| [Mao et al., 2018, Fig. 2B–E, Table 1 and S1 Text](https://doi.org/10.1371/journal.pcbi.1006469) | HCT116 monolayers at eight starting glucose concentrations, sampled at 1, 2 and 4 h. Separate oxygen consumption and glucose transport measurements in the same study. | Fit to the monolayer depletion series and cross-check against multilayer transport with the published geometry and transport assumptions. The two glucose maxima come from different fits. The oxygen half-saturation is assumed. |
| [Rousset et al., 2022, Fig. 5 and Eq. 9](https://pmc.ncbi.nlm.nih.gov/articles/PMC8803859/) | HCT116 spheroids in hanging drops with an initial 0.150 mM bulk glucose concentration. The authors inferred size-specific glucose consumption from biosensor currents. | Compare size-dependent uptake with frozen monolayer rates. The inferred interior profiles and uptake ratios depend on a biosensor and diffusion model. Raw data are available from the corresponding author. |
| [Blondeel et al., 2025, Fig. 3b and source data](https://doi.org/10.1038/s41596-025-01150-y) | Glucose and lactate in the supernatant of HCT116 spheroids in high-glucose DMEM over several days without medium replacement. The figure reports means and standard deviations with `N = 4` and `n = 8`. | Independent 3D comparison of net exchange. Recover source values and confirm medium volume, sampling schedule, and biomass or live cell count before converting a concentration slope to a per-cell rate. Keep the full series out of the monolayer fit. |
| [Schmid et al., 2016, Figs. 5–6](https://doi.org/10.1038/micronano.2016.22) | Time-resolved lactate secretion from perfused HCT116-eGFP spheroids. Fig. 5a reports 2.21 nmol/h from one 480 µm spheroid. | Independent check of whole-spheroid lactate exchange and response to changing medium. Reproduce the device flow and medium history. Keep the fluorescent derivative and per-spheroid normalization explicit. |
| [Russell et al., 2017, Fig. 1 and Methods](https://doi.org/10.1038/s41598-017-15325-5) | Basal oxygen consumption and extracellular acidification in HCT116 spheroids using Seahorse assays. The assay medium contains glucose, glutamine, and pyruvate. | Independent oxygen consumption check under the assay conditions. Extracellular acidification is a separate measurement from lactate secretion. A basal oxygen consumption measurement cannot establish an oxygen half-saturation constant. |
| [Barnes et al., 2020, Fig. 3-4 and Figs. S3-S7](https://doi.org/10.1038/s41416-020-0777-y) (PMC7188671, PMID 32152504) | HCT116 and LS174T 24 h 12-well cultures (1e5 cells/well, DMEM 5.6 mM glucose, 2 mM glutamine, 10% FBS, 0 or 10 mM lactic acid; 1H NMR). Figure 3a-b rates in fmol/cell/h; 13C3-lactate tracing; pH electrode and HCl/sodium-lactate controls. | Independent untreated HCT116 lactate/glucose exchange and enzyme/pH mechanism; net release persists under 10 mM lactic acid, so 13C entry is not an absolute import flux. |

The consolidated CSV `examples/metabolism/lactate_evidence.csv` and `lactate_evidence.py` record the primary-source lactate matrix, including Montal 2019 (HCT116 13C3-lactate relative tracing with PEPCK manipulation) and Don 2018 (MCT1/4 binding/efflux context); the latter two do not provide absolute HCT116 uptake or oxidation flux. No import or pH mechanism is promoted.

The [exchange comparison](../../../examples/metabolism/README.md#test-lactate-release) records five sets of observations and identifies the rate calibrations, estimated yields and measurements withheld from each calculation. The Blondeel workbook gives instrument readings for days 2–11. The benchmark uses the plotted concentrations, including day zero. A matched volume history and time integral of viable cell count remain unavailable. The local files are in `output/tumor-biology/sources/` and the numeric comparisons in `output/tumor-biology/uptake-check/exchange.csv`.

### Glutamine evidence matrix (HCT116)

`examples/metabolism/glutamine_evidence.csv` consolidates five primary human
HCT116 studies: Gaglio 2020 control 13C-MFA ratios (GLN/Glc 0.4867, GLN→GLU
0.9769, GLU export 0.1639, Lac/Glc 1.9752; workbook units unstated), Hao 2016
Fig. 7a (2 mM [U-13C5]glutamine, 24 h; PIK3CA WT 76.8 and mutant 97.4
fmol/cell/h), Kandasamy 2021 (KRAS mutant > WT relative 3H-glutamine transport
at 20 min), Umezaki 2026 (hypoxia+aspirin increases intracellular glutamine in
PIK3CA-MT HCT116, reversed by V-9302) and Frezza 2011 (intracellular glutamine
increases at 1% O2). Only Hao provides absolute per-cell rates at one 2 mM
concentration; concentration series and absolute glutamine/glutamate flux remain
missing, so no glutamine kinetic parameter is fitted or promoted. The glutamine
literature pass is closed under the calibrate-biology stopping rule after
checking original methods, supplements, and deposited data: Gaglio 2020 MOESM2
absolute flux units remain unresolved, supported ratios are retained, and the
question is not reopened unless a specific new measurement could change a
pending modeling decision.

### Observation/assay-model audit

`examples/metabolism/observation_evidence.csv` and `observation.py` record
resolved and missing observation inputs across Mao 2018, Rousset 2022, Blondeel
2025 and Murphy 2023. Mao's 0.2 mL/95k-cell well, 6.56 mm depth, 30.49 mm² area,
5 µL serial samples and public parameters are reproduced; original replicates,
plate geometry, meniscus/mixing and evaporation are missing. Rousset's
hanging-drop diameters, 6.1 µL drop volume, 0.150 mM boundary, diffusivities and
sensor sink assumptions are explicit; raw traces and changing drop shape are
unavailable. Blondeel has plotted means/SD and a days 4-11 balance; the protocol specifies a
96-well PrimeSurface ULA working volume of 200 µL/well, semipermeable sealing
membrane and 100 µL residual at partial refreshment. At 200 µL, days 4-11 give
585 nmol glucose loss, 3120 nmol lactate gain, 1170 nmol maximum glucose-only
lactate and 1950 nmol excess per spheroid, averaging 18.6 nmol/h per spheroid.
That is about 8.4× the 2.21 nmol/h reported by Schmid 2016 from one 480 µm
perfused HCT116-eGFP spheroid, but spheroid size/viable-cell normalization is
missing so per-cell rates cannot be compared yet. It remains unconfirmed whether
Fig. 3b used exactly 200 µL/well, and actual measured volumes, cell-free
evaporation and viable-cell integrals are missing. Murphy's 5000
cells/well, 200 µL medium, days 3/7 replacement and frozen equatorial-section
readouts exist, but replicate radial sections/segmentation uncertainty remains.
A snapshot-based readout utility (`examples/tumor_biology/spheroid_readout.py`,
`tests/test_spheroid_readout.py`) now computes outer/inhibited/necrotic/hypoxic
radii with explicit equatorial-slab, phase-code, death-model and oxygen-unit
assumptions, but it is not calibrated against confocal section definitions. No
biological mechanism or engine change is promoted from this audit.

### Storage/turnover and death/lysis-release evidence (HCT116)

`examples/metabolism/turnover_evidence.csv` and `turnover.py` record Lin 2014
(HCT116 Bax-ko; 1H/13C-MRS; starvation/PI-103 autophagy reduces intracellular
lactate and excretion reversibly; necrosis 1.5% vehicle, 3.0% 24 h starved,
4.6–6.6% PI-103), Mao 2018 (HCT116 anoxia survival; tag <0.15 µM O2 for 24 h
plus 24 h death delay; spheroid core necrosis from day 5; no metabolite release),
Blondeel 2025 (days 4–11 lactate gain 15.60 mM vs 5.85 mM glucose-only ceiling,
9.75 mM excess; ≥20.4% water loss alone) and Lee 2018 (xenograft lactate 10.01 vs
6.6 µmol/g; intracellular fraction 0.6 assumed). The Lin cells are engineered and
treated, Mao and Lin do not measure medium metabolite release on lysis, and
Blondeel lacks volume/cell-free controls and a viable-cell integral. No
stored-carbon state or death/lysis release parameter is fitted or promoted; next
measurements are untreated HCT116 lactate/glycogen time courses with medium
exchange and paired medium metabolites plus viability/lysis markers.

### Biosynthesis/growth-demand evidence (HCT116)

`examples/metabolism/biomass_evidence.csv` and `biomass.py` record Gaglio 2020
HCT116 control 13C-MFA biomass reaction (15 components; biomass flux 0.00012153,
bounds 0–0.00075465; arbitrary unstated flux units), Moscardó García 2021
benchmark of seven human biomass formulations in HCT116/CRC models, Mao 2018
HCT116 doubling times (~19 h monolayer, ~22 h spheroid; volume 1.2 pL; growth
slows below 2 mM glucose), and Shestov 2014 HCT116 glucose uptake ~100
fmol/cell/h at 750 µM glucose. Point biomass demand from Gaglio coefficients is
2.3% of measured glutamine uptake but 32.0% ARG, 13.0% ASN, 42.6% CYS, 100.1%
ILE, 30.2% LEU and 66.4% SER, with wide intervals because most exchange lower
bounds are zero. The biomass reaction omits complex lipids and nucleotides, and
Moscardó García reports growth predictions depend on biomass formulation. Thus
no growth-coupled biomass sink or absolute biomass demand rate is fitted or
promoted; next measurements are HCT116 macromolecular composition, absolute
biomass flux, and maintenance-versus-growth demand separation with a frozen held-out
growth condition.

### Respiration/ATP evidence and carbon–oxygen bound (HCT116)

`examples/metabolism/respiration_evidence.csv` and `respiration.py` record Mao
2018 HCT116 O2 consumption (6.35 ± 0.42 × 10⁻¹⁷ mol/cell/s = 228.6 fmol/cell/h),
Grassian 21%/2% glucose-lactate fluxes, Barnes untreated HCT116 glucose/lactate
rates, Frezza 2011 chronic hypoxia OCR/medium data, Russell 2017 Seahorse
spheroid OCR/ECAR, and Gaglio 2020 OCR/ATP assays. Assuming released lactate is
glucose-derived, Barnes 506 glucose / 995.6 lactate leaves 98.4% glucose carbon as
lactate and only 8.2 glucose for oxidation, accounting for 49.2 of 228.6 fmol
O2/cell/h (179.4 gap, 78%); Grassian 21% residual glucose would need 317.4 O2 vs
228.6 available. The missing O2 demand could come from glutamine/fatty-acid
oxidation, lactate recycling or assay differences and is not identified by these
measurements. Frezza reports increased glucose consumption/lactate production
with partially preserved respiration at 1% O2; Russell's ECAR is extracellular
acidification (not lactate-specific); Gaglio reports OCR/mitochondrial ATP
assays but no absolute ATP pool or turnover. No P/O ratio or ATP production
parameter is fitted or promoted; next measurement is paired OCR, 13C-substrate
oxidation and glucose/lactate exchange with cellular ATP production.

### Acidity/pH evidence matrix (HCT116)

`examples/metabolism/acidity_evidence.csv` records four primary HCT116-based
studies, and `examples/metabolism/acidity.py` checks the published bicarbonate
buffer capacity relation βcarb = 2.303 × [HCO3−]e × 10^(pHi−pHe), giving
10.1 mM/pH at 22 mM HCO3−, pHe 7.4, pHi 6.7. Swietach 2009
(`10.1074/jbc.M109.006478`) reports HCT116 spheroid core pHi ≈ 6.3 and pHe ≈ 6.9
without CA9 versus pHi ≈ 6.6 and pHe ≈ 6.6 with CA9. Hulikova 2011
(`10.1074/jbc.M111.219899`) reports HCT116 cell radius 6.55 ± 0.14 µm,
core-to-periphery pHi gradients 0.175–0.314 across CO2/HCO3−/Hepes/DIDS/DMA
conditions, CO2/HCO3− mobile buffering equivalent to ≈ 30 mM Hepes, and
H+ flux at pHi 6.7 of 0.7–7.0 mM/min across five lines (HCT116 high). Lee 2018
(`10.1038/s41416-018-0216-5`) reports HCT116 xenograft median pHe 6.71 vs 6.86,
pHi 7.00 vs 6.99, and lactate 10.01 vs 6.6 µmol/g; Barnes 2020
(`10.1038/s41416-020-0777-y`) measured medium pH 6.8 at 10 mM lactic acid with
HCl pH 6.5 and sodium-lactate controls. No paired time-resolved pH/lactate
series with known medium buffer composition/titration exists, so pH remains
separate from lactate yield and no acid field/parameter is fitted or promoted.

### Fatty-acid evidence matrix (HCT116)

`examples/metabolism/fatty_acid_evidence.csv` records four primary human HCT116
studies (Lin 2024 DOI `10.1016/j.aca.2024.342511`; Itzenhäuser 2026 DOI
`10.1111/jcmm.71393`; Giudetti 2026 DOI `10.1016/j.mcpro.2026.101554`; Zaytseva
2015 DOI `10.18632/oncotarget.3783`). Lin treated HCT116 with 100 µM
BSA-[U-13C16]palmitate for 24 h and reported >90% medium depletion, mostly
esterification into complex glycerol lipids, desaturation reduced by SCD1
knockout, and minor TCA/β-oxidation scramble, but did not report cell count or
medium volume; Itzenhäuser/Giudetti report oleate/palmitate lipid-droplet and
survival responses; Zaytseva reports FASN- and etomoxir-dependent OCR/FAO and
unchanged fluorescent palmitate uptake. None provides an absolute HCT116
per-cell uptake/oxidation flux with volume, cell count and time. Therefore no
fatty-acid kinetic parameters are fitted or promoted; the next measurement is a
cell-normalized medium palmitate/oleate time course with 13CO2/acylcarnitine/TCA
labeling and a second nutrient/FASN/inhibitor condition. Keep the fatty-acid
mechanism separate from glucose/lactate yields until such data exist.

## What can be quantified

For a well-mixed culture, the glucose removed over an interval is the change in glucose amount in the medium after accounting for any additions or sampling. Normalize by the integral of live cell count over that interval when live cell counts are available. If only spheroid-level observations are available, compare per spheroid and carry the uncertainty in biomass into any per-cell estimate.

One useful check is the low-glucose limit. Suppose a linear membrane transport law has conductance `k` and first-order intracellular consumption has slope `a`, both in amount per time per concentration. If the intracellular concentration equilibrates rapidly, the observable net uptake slope is `ka / (k + a)`. The same measured slope can arise from many pairs of `k` and `a`. A direct transport measurement or an intracellular time course can help distinguish those pairs. Another extracellular depletion curve can constrain the effective response without necessarily resolving the two processes.

The existing [four-hour check](../../../examples/metabolism/README.md#where-this-approximation-misses-the-measurements) starts at 0.10 mM. It predicts about 0.00036 mM remaining against about 0.07 mM read from the figure. On the nominal fixed-volume basis, this is roughly **3.3 times as much glucose removed**. This comparison motivates a reproduction of the assay and its model. It cannot determine the cause of the error by itself.

## Preliminary fit to the existing uptake law

A local calculation in `output/tumor-biology/uptake-check/check.py` refits the current extracellular uptake law to the rounded 4 h endpoints for starting concentrations of 0.50 and 1.32 mM. It predicts 0.033 mM remaining in the excluded 0.10 mM condition, compared with about 0.07 mM in the figure. Moving each fitted endpoint by ±0.005 mM gives a prediction between 0.031 and 0.035 mM. This sensitivity check covers rounding of the two fitted means. It does not estimate experimental uncertainty.

The calculation holds cell count and medium volume fixed. The published monolayer model also represents diffusion through the depth of the medium and a separate intracellular concentration. Reproduce that setup before attributing the remaining difference to the cell's uptake kinetics. [Mao et al., S1 Text, Monolayer agent-based model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/#pcbi.1006469.s001)

## Assay geometry sensitivity

The standalone calculation in `examples/metabolism/mao_2018_layered.py` uses 95,000 cells, 200 µL of medium, the measured medium glucose diffusivity of 0.05244 mm²/min, and the measured median cell volume of 1.2 pL. Mao Methods specify 0.2 mL glucose-free medium without FCS, 20% O2, eight starting concentrations (0.10, 0.27, 0.50, 0.72, 0.90, 1.32, 1.51, 1.77 mM), serial 5 µL sampling at 1, 2 and 4 h and four replicates; S1 Text resolves the medium in 1D and gives a 0.2 mL coarse grid of `NZB = 40` layers at `164 µm`, i.e. 6.56 mm depth, 30.49 mm² area and exactly 5 µL per layer. The script propagates diffusion through those 40 layers, removes 5 µL proportionally at 1 and 2 h, and compares direct extracellular uptake with a reversible linear membrane flux and representative intracellular compartment. A depth-averaged (bulk) reading with published parameters predicts 0.2226 and 0.7796 mM at 4 h for 0.50/1.32 mM (observed 0.22/0.80), while a top-layer reading predicts 0.332/1.039 mM. The bulk direct fit gives `Vmax = 4.972 fmol/cell/min`, `Km = 0.0698 mM`; both direct and membrane fits still predict 0.040-0.043 mM for the excluded 0.10 mM series against digitized 0.0687 ± 0.0025 mM (~11 SD residual). Original replicate trajectories, plate brand/lateral area, meniscus, evaporation and sampling depth/mixing remain unavailable. The reversible flux is a simplification of the supplemental transport equation. [Mao et al., Methods, Fig. 2B, Table 1 and S1 Text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/)

Each fit uses the two rounded 4 h endpoints above. The direct model fits maximum uptake and half-saturation. The membrane model fits maximum uptake and conductance with half-saturation fixed at the paper's 0.092 mM. The separate 0.10 mM condition has a measured 4 h concentration of about 0.07 mM.

| Assumed depth | Uptake law | Largest fitting error (mM) | Predicted sample at 4 h (mM) | Predicted bulk at 4 h (mM) |
| --- | --- | ---: | ---: | ---: |
| 4 mm | Direct | <0.001 | 0.036 | 0.028 |
| 4 mm | Membrane | <0.001 | 0.040 | 0.032 |
| 6 mm | Direct | 0.026 | 0.047 | 0.029 |
| 6 mm | Membrane | 0.042 | 0.050 | 0.032 |
| 8 mm | Direct | 0.15 | 0.072 | 0.045 |
| 8 mm | Membrane | 0.16 | 0.072 | 0.045 |

At 4 mm, both models fit the calibration points and leave a substantial low-glucose residual. At 8 mm, the low-glucose prediction is close to the figure reading while the calibration errors are large and fitted parameters reach their bounds. Doubling spatial resolution shifted the low-glucose predictions by at most 0.0012 mM. The solver checked glucose conservation across each draw and recovered constant concentration with uptake disabled.

## Joint fit of seven glucose curves

`output/tumor-biology/uptake-check/timecourses.py` converts marker centers from the original Figure 2B image using the logarithmic concentration axis. It fits 21 means at 1, 2 and 4 h, using the times listed in the methods and the seven higher starting concentrations. It records the visually present 3 h markers separately because the methods omit them from the reported 24 observations. The fit weights each reported mean equally in mM, as described in the paper. The digitized series approximate means from four replicates. The well geometry and exact sampling procedure remain unconfirmed. [Mao et al., Fig. 2B and Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/)

| Model | Fit RMSE (mM) | Held-out 1 h (mM) | Held-out 2 h (mM) | Held-out 4 h (mM) |
| --- | ---: | ---: | ---: | ---: |
| Digitized mean | | 0.063 | 0.059 | 0.068 |
| Well-mixed | 0.085 | 0.087 | 0.075 | 0.055 |
| 4 mm, direct | 0.119 | 0.094 | 0.079 | 0.053 |
| 4 mm, membrane | 0.118 | 0.094 | 0.080 | 0.055 |
| 6 mm, direct | 0.145 | 0.097 | 0.082 | 0.052 |
| 6 mm, membrane | 0.143 | 0.097 | 0.082 | 0.053 |
| 8 mm, direct | 0.205 | 0.100 | 0.094 | 0.073 |
| 8 mm, membrane | 0.205 | 0.100 | 0.094 | 0.073 |

The 0.10 mM series falls early and rises from 2 to 4 h. The approximate plotted mean ± SD ranges at 1, 2 and 4 h are 0.059–0.067, 0.056–0.062 and 0.066–0.071 mM. Each model misses at least the first two ranges. A depletion-only model in a closed well cannot increase bulk glucose. The observed rebound needs the original replicate values and sampling protocol to interpret. Doubling the layered mesh from 20 to 40 changed held-out predictions by at most 0.0012 mM.

All fits reached or approached the upper rate bound of 100 fmol/cell/min, compared with the published monolayer rate of 5.4 fmol/cell/min. The best well-mixed fit drove the half-saturation to about 20 mM, far above the assay range. A first-order uptake fit performed essentially the same (0.085 mM RMSE) with a slope of 4.78 pL/cell/min. This series under the tested assay assumptions constrains an effective uptake slope more readily than separate maximum and half-saturation parameters. The published authors used their own assay model and fitted all eight series. Their published fit and the held-out predictions here answer different questions.

## Independent 3D transfer check

`output/tumor-biology/uptake-check/spheroid.py` applies the frozen well-mixed fit to steady spherical diffusion at a surface concentration of 0.150 mM. It compares actual total uptake with hypothetical uniform uptake at the surface concentration, using the 285 µm and 453 µm diameters in Rousset et al. The radial solver matches the analytic first-order solution. This comparison transfers the HCT116 multilayer glucose diffusivity (0.001248 mm²/min) and cell volume fraction (0.5) from Mao et al. to the hanging-drop spheroids. The geometry, internal diffusivity and live-cell packing determine how much of the per-cell uptake is realized in 3D. [Mao et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/), [Rousset et al., Fig. 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC8803859/)

| Uptake parameters | 285 µm activity | 453 µm activity |
| --- | ---: | ---: |
| Rousset et al., inferred from sensor data | 85% | 70% |
| Frozen local monolayer fit | 43% | 29% |
| Mao et al., published monolayer rates | 26% | 17% |
| Mao et al., published multilayer rates | 29% | 19% |

With the frozen local fit and packing assumption, matching each reported activity separately requires effective diffusivities of 0.01477 and 0.01385 mm²/min, about 11–12 times the transferred multilayer value. These inversions expose a dependence on tissue transport and packing. The Rousset activity ratios themselves are inferred quantities, so the mismatch cannot isolate the cause or validate a replacement diffusivity.

Keep the engine uptake law while resolving these assay inputs. The strongest next data are original replicate trajectories with well and sampling metadata, paired with independent spheroid glucose measurements that include volume and viable biomass. Those would test rates in physical units as well as size dependence. The glucose evidence does not yet justify adding a transport state or calibrating oxygen, lactate, acidity, or growth coupling from this fit.

### Barnes 2020 HCT116 untreated and lactic-acid condition

`examples/metabolism/barnes_2020_hct116_rates.csv` records means ± SEM digitized
from Figures 3a-b (bar tops and error caps; n=3). Untreated HCT116 (0 mM lactic
acid) has 506 ± 30 fmol/cell/h glucose uptake and 996 ± 58 lactate release,
ratio 1.97. The ratio agrees with Gaglio's 1.975 control ratio; the Grassian 21%
yield (1.65) predicts 835 fmol/cell/h against 996 observed. With 10 mM lactic
acid (pH 6.8) the bars give 410 ± 45 glucose uptake and 1027 ± 58 net lactate
release; text reports no significant change from 0 mM. 13C3-lactate enters
pyruvate M+3 and citrate M+2 despite net release, and acidic pH rather than the
lactate anion alone drives uptake/TCA entry (sodium lactate and HCl pH 6.5
controls). These data support bidirectional lactate handling and pH coupling but
do not identify absolute lactate import kinetics because there is no medium
mass balance for tracer uptake or concentration series. The Blondeel late
carbon-balance failure is unchanged. `examples/metabolism/lactate_benchmark.py`
freezes Grassian 21% O2 as calibration, Barnes untreated HCT116 as held out,
Gaglio ratio as reserved diagnostic and a 2-SEM tolerance. The calibrated
proportional yield 1.650 predicts 834.8 fmol/cell/h against 996 ± 58 observed
(residual -160.8, combined SEM 75.8, tolerance 151.6, z=-2.12), so held-out
transfer fails and is preserved; the reserved Gaglio ratio 1.975 predicts 999.4.
This demonstrates condition-dependent yield as an unresolved mechanism.

## Comparison sequence

1. Record original medium, volume, starting live cell count, sampling and concentration uncertainty. Prefer the study's numerical data. Label any figure digitization and preserve uncertainty.
2. Reproduce the reported HCT116 monolayer calculation and compare its residuals per concentration and time. Reserve the lowest starting concentration series from local fitting as an explicit low-supply check. Published parameters used all eight series, so a run with those published values is a reproduction check.
3. Freeze the local estimates before comparing to the independent HCT116 spheroid measurements. Match the separate assay protocols and compare predicted and observed glucose, lactate or oxygen in their reported units. Separate a failure to transfer across assay conditions from an error in numerical integration.
4. Test the [late lactate balance](../../../examples/metabolism/README.md#can-a-four-day-result-predict-day-11) with measured well volumes and controls before selecting a more detailed mechanism. Treat ATP production and acid balance as separate properties requiring additional measurements.
