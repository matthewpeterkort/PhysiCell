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

See [saturable uptake](../../docs/settings-reference.md#saturable-uptake) for rules, units and competing cells, and the [metabolism plan](../../docs/plans/tumor-biology/metabolism.md) for the next measurements.
