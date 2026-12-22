# Gross study starting populations and medium recipes

The Gross adapter can give each biological replicate its own measured plating
CSV and simulation seed list. A replicate can override either input on its
own. Missing overrides use the shared `--plating-cells` CSV and `--seed`
values, or the adapter's generated population and default seed when those are
also omitted. Treatment wells and their matched control always use the same
positions input and seed within a replicate. The replicate label identifies
the biological sample. Numerical seeds remain explicit.

The `--replicate-inputs` option accepts a YAML file like this one.

```yaml
replicate_inputs:
  "1":
    positions: cells-replicate-1.csv
    seeds: [101, 102]
  "2":
    positions: cells-replicate-2.csv
    seeds: [201]
  "3":
    seeds: [301]
```

Paths in this file are relative to the file itself. Each CSV begins with
`x,y,z,type` and must have exactly `protocol.plated_cells` data rows. Pool,
phase and replication measurements can differ between CSVs while keeping the
same count. A mismatched count or unknown replicate ID stops resolution.
`WellProtocol.replicate_inputs` accepts the same mapping directly as typed
`ReplicateInput` records.

The run manifest records each case's seed, replicate, plating count, CSV path
and SHA-256. It also lists each replicate's resolved positions input and seed
list. `starting_input_reuse` groups cases that share the same CSV contents and
seed, such as a treatment and its control, and flags groups spanning multiple
biological replicate IDs. This makes exact input reuse visible even when two
paths have identical contents.

## Medium formulations

The first simulation state is at plating. `initial_nM` in the protocol, or
`--pre-dose-recipe`, sets the pre-dose concentration in every declared field.
Values are in nM and are converted to each field's model units. Omit this map
to retain the field initial concentrations from the merged cell and compound
profiles.

Each `Exchange` carries one complete fresh-medium recipe. In the Gross
adapter, `--dosing-recipe` specifies the treatment exchange and
`--refresh-recipe` specifies the later replacement. Use a YAML mapping with
one concentration per substrate. The string `dose` selects that well's
assigned drug concentration. Numeric values are fixed nM concentrations.
Recipes must cover every substrate at each exchange. `--dosing-fraction` and
`--refresh-fraction` set how much of the bath is replaced. Defaults preserve
the assigned dose and 40 nM mitogen, with complete
replacement at both AU565 exchanges.

These sample recipes include a third field named `fuel`.

```yaml
# pre-dose.yaml
drug: 0
mitogen: 20
fuel: 1000
```

```yaml
# dosing.yaml
drug: dose
mitogen: 40
fuel: 1000
```

```yaml
# refresh.yaml
drug: dose
mitogen: 15
fuel: 250
```

Pass those files as `--pre-dose-recipe pre-dose.yaml`,
`--dosing-recipe dosing.yaml`, and `--refresh-recipe refresh.yaml`.
At a 0.8 mL fill, a complete 30 nM drug replacement supplies 24,000 fmol.
An exchange records bath delivery and disposal through the native schedule.
The adapter preserves cellular drug and protein pools.

## Use the protein renewal profile

Pass the directory containing the released concentration table and a new
study filename. This exports an editable study without running a well.

```sh
PYTHONPATH=python python examples/flat_well/gross_study.py "$PLATE_DIR" \
  build/gross-renewal.yaml --well R1-T8 --protein-renewal
```

The equivalent Python option is `gross_study(source, protein_renewal=True)`.
The profile adds glucose, oxygen, lactate, amino acids and precursors for
CDP and adenylates alongside mitogen and drug. The [synthetic recipes](../examples/flat_well/profiles/components/renewal.yaml)
supply nutrients from plating onward. Override any stage with a complete
eight-field recipe. The well monitors drug, residue, cytidine and
adenosine inventories. The compound still owns drug permeability,
activation and binding. Unknown AU565 inputs remain in `coverage.json`.

Omitting the flag keeps the original two-field model. Use a separate
`--cell-profile` for custom biology, or edit the exported study's cell
block and keep its inventory declarations. Both examples observe
apoptosis unless execution is explicitly selected. These rates and
nutrient concentrations are numerical controls without AU565 calibration.

The adapter's pre-dose and exchange recipe options use nM. Direct protocol
inputs use `initial_nM` and `Exchange.fresh_nM`. Existing recipes with only
drug and mitogen continue to resolve unchanged. A newly declared substrate
must be included in each fresh recipe before the study can resolve.

## Change a mechanism without editing code

Copy [profiles](../examples/flat_well/profiles) into a working directory.
Both Gross commands accept `--profiles-dir`, and the Python functions
accept `profiles_dir=Path(...)`. Keep the `components` subdirectory.
The study records the files used and their hashes. Regenerate the study
after changing a source file. The exported study and each resolved
`model.yaml` show the values that reach the simulator.

| File under `profiles/components` | Editable inputs |
| --- | --- |
| [gross.yaml](../examples/flat_well/profiles/components/gross.yaml) | Plated cells, area, volumes, mesh, exchange times, sampling, reporter bins and follow-up. Explicit recipe and observation arguments take precedence. |
| [renewal.yaml](../examples/flat_well/profiles/components/renewal.yaml) | Protein costs, pool amounts, uptake, energy coupling, maturation and recycling. The `sustained` section overrides the short pulse inputs in a Gross well. |
| [replication-control.yaml](../examples/flat_well/profiles/components/replication-control.yaml) | Helicase loading, licensing requirement, number of concurrent forks and the CHK1 response. Change `forks.firing_regulators` to `[]` to remove inhibition while retaining the active CHK1 pool. |
| [bax-traffic.yaml](../examples/flat_well/profiles/components/bax-traffic.yaml) | BAX return, association and dissociation rates and `pore_counting`. Recruitment inherits the original epithelial pore reaction's rate and regulation unless supplied explicitly. |

For example, export a matched pair with replication control and reversible
BAX assembly. The final flag selects a synthetic execution mechanism. Omit
it to record cleavage without committing death in the supplied profile.

```sh
cp -R examples/flat_well/profiles build/my-profiles
PYTHONPATH=python python examples/flat_well/gross_study.py "$PLATE_DIR" \
  build/experiment.yaml --profiles-dir build/my-profiles --well R1-T7 \
  --replication-control --bax-traffic --apoptosis-target-sites 4
```

Use `--protein-renewal` alone for renewal without dynamic licensing.
`--replication-control` includes renewal. The optional `--bax-traffic`
flag is independent. The [reduced-well diagnostic](au565-mechanism-validation.md)
uses loading to seed G1, enables BAX trafficking by default and accepts
`--no-bax-traffic` to restore the one-step example. Its optional
`--control-durations` reads only the untreated worksheet. Positions and
cycle age remain synthetic. For individual measured plating states use
`--plating-cells` on the full adapter.
