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

The [exchange comparison](../../../examples/metabolism/README.md#test-lactate-release) records five sets of observations and identifies the rate calibrations, estimated yields and measurements withheld from each calculation. The Blondeel workbook gives instrument readings for days 2–11. The benchmark uses the plotted concentrations, including day zero. A matched volume history and time integral of viable cell count remain unavailable. The local files are in `output/tumor-biology/sources/` and the numeric comparisons in `output/tumor-biology/uptake-check/exchange.csv`.

## What can be quantified

For a well-mixed culture, the glucose removed over an interval is the change in glucose amount in the medium after accounting for any additions or sampling. Normalize by the integral of live cell count over that interval when live cell counts are available. If only spheroid-level observations are available, compare per spheroid and carry the uncertainty in biomass into any per-cell estimate.

One useful check is the low-glucose limit. Suppose a linear membrane transport law has conductance `k` and first-order intracellular consumption has slope `a`, both in amount per time per concentration. If the intracellular concentration equilibrates rapidly, the observable net uptake slope is `ka / (k + a)`. The same measured slope can arise from many pairs of `k` and `a`. A direct transport measurement or an intracellular time course can help distinguish those pairs. Another extracellular depletion curve can constrain the effective response without necessarily resolving the two processes.

The existing [four-hour check](../../../examples/metabolism/README.md#where-this-approximation-misses-the-measurements) starts at 0.10 mM. It predicts about 0.00036 mM remaining against about 0.07 mM read from the figure. On the nominal fixed-volume basis, this is roughly **3.3 times as much glucose removed**. This comparison motivates a reproduction of the assay and its model. It cannot determine the cause of the error by itself.

## Preliminary fit to the existing uptake law

A local calculation in `output/tumor-biology/uptake-check/check.py` refits the current extracellular uptake law to the rounded 4 h endpoints for starting concentrations of 0.50 and 1.32 mM. It predicts 0.033 mM remaining in the excluded 0.10 mM condition, compared with about 0.07 mM in the figure. Moving each fitted endpoint by ±0.005 mM gives a prediction between 0.031 and 0.035 mM. This sensitivity check covers rounding of the two fitted means. It does not estimate experimental uncertainty.

The calculation holds cell count and medium volume fixed. The published monolayer model also represents diffusion through the depth of the medium and a separate intracellular concentration. Reproduce that setup before attributing the remaining difference to the cell's uptake kinetics. [Mao et al., S1 Text, Monolayer agent-based model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/#pcbi.1006469.s001)

## Assay geometry sensitivity

The standalone calculation in `output/tumor-biology/uptake-check/layered.py` uses 95,000 cells, 200 µL of medium, the measured medium glucose diffusivity of 0.05244 mm²/min, and the measured median cell volume of 1.2 pL. It models diffusion through the depth of the medium and compares two uptake laws at the cell layer. One consumes glucose directly from the medium. The other exchanges glucose across a membrane using a reversible linear flux and consumes it from a representative intracellular compartment. Both runs assume constant cell count, zero initial intracellular glucose, and unreplaced 5 µL samples drawn from the top. Well depth and the sampling location are sensitivity inputs. The reversible flux is a simplification of the supplemental transport equation. [Mao et al., Fig. 2B, Table 1 and S1 Text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6218095/)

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

## Comparison sequence

1. Record original medium, volume, starting live cell count, sampling and concentration uncertainty. Prefer the study's numerical data. Label any figure digitization and preserve uncertainty.
2. Reproduce the reported HCT116 monolayer calculation and compare its residuals per concentration and time. Reserve the lowest starting concentration series from local fitting as an explicit low-supply check. Published parameters used all eight series, so a run with those published values is a reproduction check.
3. Freeze the local estimates before comparing to the independent HCT116 spheroid measurements. Match the separate assay protocols and compare predicted and observed glucose, lactate or oxygen in their reported units. Separate a failure to transfer across assay conditions from an error in numerical integration.
4. Test the [late lactate balance](../../../examples/metabolism/README.md#can-a-four-day-result-predict-day-11) with measured well volumes and controls before selecting a more detailed mechanism. Treat ATP production and acid balance as separate properties requiring additional measurements.
