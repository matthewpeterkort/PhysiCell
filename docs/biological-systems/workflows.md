# Assemble a model and compare experiments

Use the repository root and an environment with the Python dependencies installed. The examples use synthetic inputs. They exercise the implementation without estimating biological rates.

## Assemble feedback without a study

The [feedback manifest](../../examples/flat_well/feedback/model.yaml) defines the starting plate and profiles in one file. The cell owns the pools. Two modification cycles read each other's active forms and compete with a third ATP consumer. Omit the last profile to remove the third ATP consumer.

```sh
export PYTHONPATH=python
python -m physicell.composition examples/flat_well/feedback/model.yaml build/feedback \
  --capacity 1024 --precision fp32
./project_gpu --validate build/feedback/model.yaml --capacity 1024
./project_gpu build/feedback/model.yaml --run-dir build/feedback/run --capacity 1024
```

Choose a fresh output directory. The first command writes ordinary native YAML and a `report.json` containing parameter values, consumers, sources, changes, generated terms, allocation policies and storage estimates. The second command runs the actual native packer. Its chemistry layout includes the compiled scalar size, table bytes, pool and flux bytes at capacity and maximum workspace width. These figures exclude other cell state, fields, graphs and backend allocations. For actual batch size and allocated scratch, enable `PHYSICELL_REPORT_PHASE_TIMES=1` on a diagnostic run.

```python
from physicell import Model
from physicell.composition.model import assemble
from physicell.study_profiles import read_input

path = "examples/flat_well/feedback/model.yaml"
model, report = assemble(path)
print(report["locations"]["activate_A_rate"])
without_load = Model.from_profiles(*read_input(path)["profiles"][:-1])
print(without_load.inspect_chemistry(capacity=1024, precision="fp32"))
```

A profile can be an inline mapping or a file. Each activating profile has one identity, `name` or `scope:name`. Scope distinguishes module activations. It does not rename native species. Use distinct pool names for material in distinct compartments. Declare `exports` as absolute setting paths, `imports` as a map from each required path to its owner, and `requires` for ordering without a shared quantity. The owner must appear earlier. A configuration dependency cycle is invalid. Biological feedback reacts to the previous committed state, so both cycles can operate together.

Two profiles cannot both initialize the same pool, even to the same amount. For a deliberate override list its exact path in `replaces`. Named parameter edits use `parameters/NAME` and keep the original units. Inspect `changes` for both values and sources. The resolver rejects duplicate activations, unknown imports and unused replacements before launching a well.

## Separate a large inline study

Run `python -m physicell.experiments split frozen/study.yaml --name modular` on an [integrated well study](../well-study.md). It writes `frozen/modular.yaml` and `frozen/modular.profiles/`. The original files stay in place. The new manifest keeps the same data root and preserves existing references. Inline protocol, observations, cell, compound and condition each get their own base file. Ordered additions receive numbered filenames under `modules/`. Only the list in the manifest activates modules. The [CI check](../../tests/python/tools/test_boundaries.py) compares the resolved native YAML for both wells before and after this split.

## Run matched wells

The [comparison](../../examples/flat_well/study.yaml#entry-comparison) changes entry and activation independently. The [paired restoration](../../examples/flat_well/study.yaml#entry-interaction) starts with both blocked, then restores each alone and together. Both use the same study, plate and seed.

```sh
export PYTHONPATH=python
python -m physicell.experiments preview examples/flat_well/study.yaml#entry-comparison \
  --capacity 256 --precision fp32
python -m physicell.experiments run examples/flat_well/study.yaml#entry-interaction build/rescue \
  --executable ./project_gpu --capacity 256 --backend cuda --revision "$(git rev-parse HEAD)" --diagnostic
python -m physicell.experiments read build/rescue/comparison.json --time-min 120 \
  --quantity chemical_pool_dFdCTP --metric chemical_pool_dFdCTP_fmol \
  --interaction entry activation entry__activation --summary
```

Use `preview --details` for a JSON record per case. The experiment runner validates all models and checks the pairing before launching the first one. In Python, use `WellStudy.with_parameters(changes, reason=...)` for a single intervention. Use `Comparison.factorial(study, factors)` for each individual factor and every pair. Factors must change disjoint sets of parameters. Use `cases` for arbitrary explicit combinations.

The interaction is the joint result minus both individual results plus the reference, paired within each seed, variant, well, plate and replicate. `--summary` reports the 10th percentile, median and 90th percentile across seeds, the observed and expected counts and any missing seeds. These describe simulation variation. Only exact sample times are read. An unavailable time or quantity yields a null value. Reading saved tables never launches the engine.

## Allocate work and retain results

`WellStudy.prepare(...)` freezes inputs and validates every case before execution. `prepared.execute()` processes one model at a time. Alternatively, workers can call `prepared.execute_case(index)` on distinct indices from the same prepared study on a shared filesystem. After they finish, call `prepared.collect()` once. Collection verifies each case receipt against the study and its predictions, then streams the tables in manifest order. Missing or modified case results prevent publication.

The default preserves complete snapshots. To limit temporary output, use `--temporary-snapshots DIR` and select `observation.flux_output: well` in the study. The [snapshot settings](../settings-reference.md#intracellular-chemistry-and-replication) describe the tradeoff. Keep complete frames when later work needs arbitrary individual-cell trajectories. Preserve the event logs, prepared models and study manifest for reproducibility.

## Audit completed cases

```sh
python -m physicell.experiments audit build/rescue/reference/study.json
```

The audit checks the stored sample schedule and the live-cell count identity. It reports the maximum absolute residual in fmol and the largest relative residual across samples with positive supply. Supply includes the opening inventory, additions and insertions. Each quantity keeps its own denominator. A zero-supply series reports a null relative residual. Use `--case-index` to audit one completed worker before collection.

In a [historical host-only comparison](https://github.com/matthewpeterkort/PhysiCell/blob/bb1e3c2d89e0840aea8442ec0c6c7001a28d92a4/tests/python/profile_resolution.py) of 64 flat-well models across 32 seeds, both approaches produced identical settings hashes. Peak traced Python allocations were 1,073,090 bytes for streaming versus 4,528,553 bytes for holding every resolved model. This excludes native execution and the cost of loading the original study. The case manifest and final tables still scale with the number of wells.
