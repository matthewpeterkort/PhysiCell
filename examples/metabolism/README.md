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

See [saturable uptake](../../docs/settings-reference.md#saturable-uptake) for rules, units and competing cells.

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
