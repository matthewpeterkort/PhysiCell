# What PhysiCell still needs for exploratory experiments

This inventory covers the Python workflow on `feature/cell-shape` at `9ca62d6` with local changes present during review. It lists 12 existing capabilities, 22 opportunities for Python tooling, one binding gap, nine engine changes and two optional integrations. For the physical and biological assumptions of a well, see [Well mechanisms](well-mechanisms.md).

**First priority** — Take an ordinary model, make two independent variants, see exactly what changed, run both with the same starting inputs and compare a user-defined measurement. Do this with one flat well and one spatial example before designing a larger API.

**Second priority** — Run to a decision point, observe live state and apply a validated intervention. Saving the same history once and branching it becomes useful here.

## How to read the list

Each row describes a specific task. **Ready** means an existing public path covers it. **Python** means the pieces exist but a reusable workflow is missing. **Binding** means the relevant C++ operation exists without a Python equivalent. **Engine** means a new runtime behavior or interface is needed. **Optional** marks a separate integration that can wait for a concrete use case. The assessment applies to this repository.

### 1. Find out what a model can do

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 1 | Open a model, find a cell type and inspect its phenotype | Ready | `Model.from_yaml()`, `cell_types`, `get_cell_type()`, `phenotype` and `settings`. |
| 2 | Find all editable inputs in one place | Python | Combine named paths, current values, units, provenance and allowed choices. Distinguish explicitly set, inherited, inferred and disabled values. |
| 3 | Find available measurements before launching | Python | Expose a catalogue of possible columns, units, enabling options and output cadence. Snapshot metadata already describes captured columns after a run. Exact native availability may require setup introspection. |
| 4 | Trace a setting to its consequences | Python | Study coverage maps parameter names to settings. Extend it to show the affected reaction, limiting resource, downstream transition and which outputs can reveal a change. Highlight observation-only settings. |
| 5 | Validate a proposed experiment cheaply | Python | `Model.validate()`, study resolution and CLI `--validate` exist. Present one report with invalid inputs, missing files, unsupported mechanisms and assumptions. Distinguish a Python check from native acceptance. |

[Model API](../python/physicell/model.py) · [Profiles and evidence](../python/physicell/study_profiles.py) · [Settings](../docs/settings-reference.md)

### 2. Build and change a hypothesis

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 6 | Change rates and regulatory inputs | Ready | `with_reaction_rates()` returns a new network. Apply it with `CellType.configure()`. Other typed inputs can use dataclass replacement. |
| 7 | Add an interaction using existing math | Ready | Declare species, inventories, reactants, products and regulators. Supported laws include constant, first order, saturation, mass action and enzyme kinetics. |
| 8 | Reuse a mechanism with evidence | Ready | `WellStudy.with_profile()` supports named overlays and explicit replacements. Unknown measurements stay empty. Active references need numerical values, including in diagnostic runs. |
| 9 | Make a safe, named variant of any model | Python | Return an independent model, target named records, check units and show a diff of resolved settings. Avoid mutating the reference through a nested dictionary. |
| 10 | Turn a mechanism off and back on | Python | Support distinct operations for setting a flux to zero, removing a component and restoring an inherited definition. Check dependent pools, readers and writers. These operations can have different effects. |
| 11 | Compose independent mechanisms in non-well models | Python | Reuse the profile merge and conflict checks without requiring a well protocol. Report collisions over shared pools, rate ownership and output names. Native setup remains authoritative. |
| 12 | Supply new equations or persistent internal state | Engine | Existing reaction laws, CSV rules and compiled extensions cover some cases. Arbitrary runtime equations and custom state transitions need explicit semantics for units, budgets, division, removal and restart. |

[Reaction API](../python/physicell/chemistry.py) · [Current intervention scripts](../examples/flat_well/study_controls.py) · [Extension boundaries](../docs/engine-architecture.md#compiled-model-extensions)

### 3. Set up the experiment

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 13 | Seed a heterogeneous population | Ready | Position files, per-cell measurements, founder distributions, empirical rows and segmented biopsy import are available. Supported per-cell overrides depend on the input field. |
| 14 | Set up a spatial environment | Ready | Configure 2D or 3D grids, fields, boundaries, uptake, mechanics and cell behavior. The documented grid supports one to eight substrates. |
| 15 | Schedule a known intervention | Ready | The model accepts timed medium and boundary changes and scheduled cell insertions. Whole-well medium operations act uniformly. |
| 16 | Reuse the same starting population across variants | Python | Existing studies can freeze and hash plating tables. Generalize that to any model, record initial fields and seeds, and verify actual starting state. The same seed alone does not guarantee identical histories. |
| 17 | Select cells and regions consistently | Python | Build reusable selections for type, spatial window, generation, ancestry, phase, neighborhood and prior events over saved data. Define whether membership is frozen at selection or recomputed. |
| 18 | Target a region or cohort during a run | Engine | A selection over saved data cannot change live state. Add explicit supported operations with a target, effective time, units and receipts for what actually changed. |

[Founders](../python/physicell/founders.py) · [Biopsy](../python/physicell/biopsy.py) · [Medium schedules](../docs/settings-reference.md#assay-medium-schedule)

### 4. Run comparisons without writing another study script

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 19 | Sweep declared parameters and match controls in wells | Ready | `resolve_profiles()` expands the Cartesian product of declared values. `WellStudy.resolve()` combines variants, volumes, wells and seeds. `FlatWellAssay` compares doses with vehicle. |
| 20 | Run variants of an arbitrary model | Python | Accept a base `Model`, named transformations, a seed list and output options. Reuse the same interface for a 3D model, a flat well or a mixed cell population. |
| 21 | Choose the experimental design | Python | Add one-at-a-time, paired rows, constrained combinations and reproducible sampling from declared ranges. Keep numerical settings separate from biological interventions. |
| 22 | Preview the cost | Python | Show case count, time steps, expected frames, requested columns and a storage estimate before launching. Flag combinations that duplicate a resolved model. |
| 23 | Run multiple cases concurrently | Python | `WellStudy.run()` uses sequential subprocesses. The native Python module serializes calls with a mutex. Use isolated workers with explicit GPU and memory budgets for independent jobs. |
| 24 | Resume a partially completed study | Python | Track per-case status, preserve successful cases and retry failed ones only after checking inputs and executable identity. Current per-run checkpoints and study manifests provide part of this. |
| 25 | Reproduce an experiment from a notebook | Python | Generalize the well manifest to ordinary runs. Keep resolved YAML, file hashes, build identity, backend, precision, random seeds, interventions, units and observation definitions together. |

[Well resolution and execution](../python/physicell/study.py) · [Assays](../python/physicell/assay.py) · [Native module](../src/python_module.cpp) · [ARC launch script](../scripts/arc/run.sbatch)

### 5. Interact with a simulation

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 26 | Run to completion and resume unchanged inputs | Ready | `Model.simulate()` supports periodic checkpoints and `resume_from`. The latest periodic checkpoint replaces the previous one. Snapshots are analysis outputs. |
| 27 | Pause and continue from Python | Binding | C++ `Simulation` already has `time`, `advance`, `checkpoint`, `restore` and `finish`. Bind their lifetime and cleanup safely. Report actual time since advance stops at a diffusion boundary or the horizon. |
| 28 | Read selected live values at a pause | Engine | Expose consistent read-only copies or reductions of selected columns, fields and events. Include exact IDs, clock and sampling side. Avoid exporting the entire population at every step. |
| 29 | Respond to a measurement | Engine | Add a decision point where Python can inspect a batch, stop or request a supported action. Specify cadence, threshold crossing, repeated firing and whether the measurement preceded an intervention. |
| 30 | Apply an unscheduled intervention | Engine | Start with a future medium exchange on a declared substrate. Validate time, units, conflicts, field balance and checkpoint replay. Allow other actions only when their owners can apply and record them. |
| 31 | Branch from one identical past | Engine | Restore the unchanged parent checkpoint and supply a separate validated future intervention list. Preserve random state, clocks, lineage and prior events. Record the parent and the changes. Keep ordinary restart checks intact. |
| 32 | Test a custom Python response law during a run | Engine | If needed, pass batches of selected observations at a defined cadence and accept bounded requests. Native code must resolve competing demands and commit outcomes. Compiled extensions remain available for hot paths. |

**Important distinction.** A fixed pair of schedules can already be run twice from time zero. Branching matters when the shared history is expensive or when the intervention depends on a state discovered during the run. The [restart test](../tests/python/integration/test_checkpoint.py#L434) checks that even adding a comment to the input triggers an input mismatch. A branch must preserve compatibility with stored state.

[C++ session](../src/engine/run.h) · [Checkpoint and step order](../src/engine/run.cpp#L201) · [Python runner](../python/physicell/runner.py) · [Restart guide](../docs/user-guide.md#checkpoint-and-restart)

### 6. Observe and explain what happened

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 33 | Read cells, fields, contacts and material balances | Ready | `Snapshot` provides read-only arrays, selected blocks, exact IDs, graph access and well material accounting. Availability depends on saved data. |
| 34 | Follow mothers, daughters and deaths | Ready | Event readers, `WellHistory`, lifetime keys, sister pairing, reporter rescoring and sampled fields already exist. Use ID plus generation when one daughter keeps the mother's ID. |
| 35 | Define a new readout over saved data | Python | NumPy already handles custom calculations. Add a standard callable with a name, units, required columns, sampling times and a missing-data policy. Reuse it across all cases. |
| 36 | Save just the requested metrics | Engine | Study readouts select data after snapshots are captured. Add reductions or selected capture at independent sampling intervals when the full snapshot cost is prohibitive. |
| 37 | Compare runs in one table | Python | Join results by variant, seed, replicate, time, region and metric. Separate unavailable values from zero. Keep observed reporter calls distinct from simulated events. |
| 38 | Find where two histories diverge | Python | Compare aligned frames and event streams, report the earliest observed difference, and show upstream resources and affected cells. Flag the resolution limit between frames. |
| 39 | Explain why an update was limited | Engine | Use existing balance and rate outputs first. For otherwise invisible decisions expose optional requested, granted and limiting amounts or the failed gate for selected cells. |
| 40 | Visualize a comparison | Python | PyVista cell clouds and grids, SVG rendering and comparison scripts exist. Add shared axes, matched time sliders, treatment markers, lineage views and exportable trajectories. |

[Snapshots](../python/physicell/snapshot.py) · [Lineage](../python/physicell/lineage.py) · [Microscopy](../python/physicell/microscopy.py) · [Observations](../python/physicell/well_observations.py) · [Visualization](../python/physicell/visualization.py)

### 7. Decide what is worth investigating next

| # | Task | Status | What exists or what would close the gap |
|---|---|---|---|
| 41 | Compare well predictions with observations | Ready | `score_study()` preserves missing data, seed variation, replicate summaries and envelopes. This is optional for exploratory runs. |
| 42 | Find influential assumptions | Python | Summarize effect sizes across seeds and declared ranges. Include interactions and cases where two mechanisms give similar endpoints but different intermediate signals. |
| 43 | Check numerical robustness | Python | Package matched timestep, chemistry substep, mesh and precision comparisons for arbitrary metrics. Reuse existing study controls and precision scripts. |
| 44 | Separate model uncertainty from random variation | Python | Report within-setting seed variability, between-setting variation and independent replicate differences separately. Label synthetic values and transferred assumptions. |
| 45 | Import pathway evidence | Optional | An external Python adapter can propose profile fragments and citations. Preserve unknown quantities, compartments and conflicts. Require explicit inputs before simulation. |
| 46 | Integrate learned models | Optional | Start with offline generation of starting populations or post-run scoring. Live inference only becomes necessary if predictions must feed back during a run. |

[Scoring](../python/physicell/study_scoring.py) · [Precision checks](../tests/python/tools/compare_precision.py) · [Population comparison](../scripts/compare_populations.py)

## A working example with the existing API

From the repository root with the local Python package on the import path, the following prepares cases without launching a simulator.

```python
from pathlib import Path
from physicell.study import WellStudy

root = Path("examples/flat_well")
base = WellStudy.from_yaml(root / "study.yaml")
variant = base.with_profile(root / "profiles/dctp-turnover.yaml")

for case in variant.resolve():
    print(case.key, case.coverage["resolved"]["active_DCTPP1"])

assert len(list(base.resolve())) == 2
```

The check generated vehicle and exposure for each of two initial enzyme amounts, 0 and 0.0001 fmol, using seed 17. The original study still resolved to two wells. This checks input preparation only.

## Suggested first acceptance test

Use the same Python workflow on the flat-well example and a spatial tumor–immune example. Create a reference and one changed case with an explicit seed. Confirm that the resolved diff contains only the intended input changes. Record a time course and one spatial or molecular intermediate, reopen the saved results and calculate a second metric without rerunning. The original model should remain unchanged.

A later interactive test should resume the same checkpoint twice. With no added action, both continuations should match uninterrupted execution. With one future exchange, confirm identical pre-exchange state, one recorded exchange, the expected field balance and the downstream response. Invalid past events and incompatible model edits should still fail.

## Verification scope

Reviewed the local Python APIs, native entry points, checkpoint compatibility checks, study scripts, guides and tests. Ran `tests/python/api` and `tests/python/tools/test_study_config.py` with Python 3.13 and PyVista. 192 passed and 12 device-dependent tests skipped. No native simulation was run. The proposed additions have not been implemented. The priority order reflects the goal of rapid hypothesis exploration.
