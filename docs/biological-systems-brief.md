# Simple experiments on a high-performance PhysiCell engine

Use the [directory and composition guide](biological-systems/README.md) to locate each responsibility and the [bottom-up implementation plan](biological-systems-implementation-plan.md) for migration order and large-model acceptance. This brief describes the analyst experience.

An analyst sees no active metabolite after treatment. Did the drug fail to enter the cell, or did it enter and fail to activate? They should be able to ask that question in a few lines, inspect every assumption and run on the existing executable.

## Three problems worth separating

| Problem | How to recognize it | First action |
| --- | --- | --- |
| Model authoring | The experiment is possible, but an analyst has to navigate internal records or add a Python branch. | Expose named, unit-checked changes over a study. |
| Model expressiveness | Two physical interventions necessarily collapse to the same internal state even though the assay distinguishes them. | Identify the smallest missing quantity, transition or observation. |
| Execution cost | Equivalent models give the same results but one launches more kernels, moves more bytes or fits fewer cells. | Compare the resolved inputs, state layout and measured work. |

**Start with model authoring under a performance constraint.** The [control script](../examples/flat_well/study_controls.py) already expresses both interventions. The [profile resolver](../python/physicell/study_profiles.py) already records where parameters land. [Native setup](../src/engine/setup/chemistry/reactions.cpp) resolves reaction terms and inventories. The first experiment can reuse all three.

## The analyst's view

This **proposed syntax** names a study and declares independent changes relative to the same reference. The underlying [study](../examples/flat_well/study.yaml) supplies the protocol, vehicle, exposure, seed and readouts. Its [numerical profile](../examples/flat_well/profiles/gemcitabine-numerical.yaml) labels the rates as synthetic.

```yaml
study: examples/flat_well/study.yaml
cases:
  reference: {}
  closed:
    influx: [0, um/min]
    efflux: [0, um/min]
  no_activation:
    activation: [0, 1/(mM min)]
```

The analyst should see the following before launch.

| View | Example |
| --- | --- |
| Compare | Three cases × two matched wells × one seed = six runs. Inspect intracellular parent and active metabolite in fmol summed over the well immediately before washout at minute 120. |
| Inspect a change | In the third case, effective cytoplasmic phosphorylation changes from 0.1 to 0 in 1/(mM min). Keep the original source and the override reason separately. |
| Trace the mechanism | The [first phosphorylation reaction](../examples/flat_well/profiles/gemcitabine.yaml) consumes parent drug and ATP and produces dFdCMP and ADP. Trace the two subsequent reactions to dFdCTP. |
| Audit the experiment | Expand inherited values, explicit overrides, units, evidence, parameter consumers, observation rules and input hashes. Export the exact native YAML for each run. |

Keep unknowns, conflicts and consequential assumptions visible even in the short view. An ambiguous name should identify both candidate quantities and their units. Setting a rate to zero, deleting a reaction and withholding its substrate have different meanings. Retain the complete reaction network as an editable input. Changing an observation should reuse saved frames whenever they contain the required data.

The [historical synthetic controls](well-progress.md#w0--untreated-controls-and-balances) show why the second readout matters. At minute 120, both blocked cases had zero active drug. The closed arm retained zero parent drug and the activation-blocked arm retained about 0.00247 fmol.

## Where the computation belongs

The six rows below group work by execution responsibility. The [computational primitives catalog](computational-primitives.md) separately inventories model operations, numerical methods, runtime services and analysis. Use its distinguishing tests before adding a new mechanism.

| Work | Capabilities | Cost and ownership |
| --- | --- | --- |
| Resolve once per distinct model | Names, units, graph dependencies, compartments, shared inventories and output selection | Prepare typed indices and share immutable profiles. Keep names, provenance and explanations on the host. |
| Update local continuous state | Reactions, differential equations, compartment exchange, regulation and resource constraints | Use packed terms and rates. Evaluate requests against the same available pools and credit only committed transfers. |
| Update discrete state and history | Stochastic transitions, delays, memory, checkpoints, division and inheritance | Allocate state for participating profiles where feasible. Preserve random draw identity and lifecycle ownership. |
| Exchange across space | Diffusion, contacts, mechanical forces and competition within a voxel | Let spatial and transport phases own their synchronization. Name the point at which each downstream consumer sees the update. |
| Coordinate clocks | Reaction substeps, transport, phenotype, mechanics and sampling | Preserve the [existing ordering](../src/simulation/population/timestep.cpp). Change cadence only after checking convergence and event timing. A feedback loop can span updates. |
| Analyze experiments | Observation, parameter sensitivity, uncertainty and replicate comparisons | Reduce or stream required data. Measure output costs separately. Keep inference and parameter sweeps outside the cell update. |

**A concrete performance risk.** [Workspace width](../src/simulation/cell/chemistry/allocation.h) depends on species, reactions, counting mode and nucleotide terms. [Column setup](../src/simulation/population/storage/column_setup.h) takes the maximum width across profiles. Above 192 scalars, the [chemistry kernel](../src/simulation/population/phenotype/chemistry/advance.cpp) uses batched scratch. A rare, complex cell type can change how the whole population executes. Benchmark that boundary before adding a scheduler. The threshold is a property of revision `c4f8ce4`, not a biological setting.

## Ten terms that change the design

The terms are ranked by their effect on what we build.

| Rank and term | What it means for PhysiCell | Ask an agent to… |
| --- | --- | --- |
| 1. [Algorithm–schedule separation · Halide](https://halide-lang.org/) | The analyst defines the calculation while the engine chooses a legal order, layout and batching strategy. | Test two schedules against identical event and material histories. |
| 2. [Zero-overhead principle · C++](https://en.cppreference.com/cpp/language/Zero-overhead_principle) | Unused features should cost nothing, and enabled abstractions should compete with direct implementations of equivalent work. | Check disabled allocations and launches, then compare equivalent enabled models. |
| 3. [Declarative grammar · Vega-Lite](https://vega.github.io/vega-lite/) | A small vocabulary lets researchers specify a comparison without writing procedural steps. | Express the intervention set in data and reject ambiguous edits. |
| 4. [Progressive disclosure · Nielsen’s print dialog example](https://www.nngroup.com/articles/progressive-disclosure/) | Start with the decision the analyst is making and reveal the detailed controls on demand. | Trace a parameter to its units, evidence and consumers without opening C++. |
| 5. [Intermediate representation · MLIR](https://mlir.llvm.org/docs/LangRef/) | A shared internal form gives Python and YAML the same meaning before execution. | Show whether existing resolved settings and packed profiles suffice before adding a representation. |
| 6. [Lowering · MLIR Toy](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-5/) | Preparation translates concise declarations into concrete operations the engine already understands. | Prove a named change emits the same settings as a hand-authored model. |
| 7. [Stoichiometric matrix · Catalyst](https://docs.sciml.ai/Catalyst/stable/network_analysis/odes/) | Coefficients specify how a reaction changes each pool independently of what determines its rate. | Check inventories against committed reaction amounts with an independent calculation. |
| 8. [Physical plan · DuckDB](https://duckdb.org/docs/2.0/guides/meta/explain) | An inspectable plan shows the work implied by a study before it runs. | Report active profiles, columns, scratch strategy, estimated bytes and requested outputs. |
| 9. [EXPLAIN ANALYZE · DuckDB](https://duckdb.org/docs/2.0/guides/meta/explain_analyze) | An optional measured report exposes the work actually performed. | Compare estimates with actual allocations, launches, active rows and elapsed time in a separate profiling run. |
| 10. [Roofline model · NERSC](https://docs.nersc.gov/tools/performance/roofline/) | Arithmetic intensity and hardware ceilings help distinguish data movement from computation as the bottleneck. | Profile the limiting kernel before proposing fusion, tiling or layout changes. |

### What carries over from neighboring fields

- **Image processing.** Borrow Halide’s algorithm–schedule separation. A reorder that works for independent pixels can change which cell receives a scarce nutrient. Preserve shared budgets, time and random draws.
- **Databases.** Borrow physical plans and measured execution reports. An unobserved reaction may still consume ATP or alter a later fate. Prove that an operation has no downstream effects before removing it.
- **Visualization.** Borrow declarative grammar and progressive disclosure. Charts can supply aesthetic defaults. Biological inputs need explicit values and provenance. The short and detailed views must describe the same experiment.

## What would convince us?

**Professional standard.** Test whether a researcher can make a correct change and explain its consequences. Independently test the cost of expressing it. A shorter file can hide a changed control. A faster run can silently perform less biology.

**Raw material.** Start from the study, profiles, plate CSV, per-case native YAML and immutable input hashes. Follow them through packed profiles, cell storage, actual kernel launches, exchange receipts, cell events and snapshots. Keep raw timings, compiler settings, backend, device model and run order. Avoid judging an optimization from one summary table.

**Analyst test.** Give a researcher unfamiliar with the implementation three tasks using the existing interface and the proposed one in alternating order. Ask them to block activation without changing transport, find which ATP pool pays for that reaction and explain why the same override is invalid for the second compound. Record successful completion, time to a correct result, unintended edits and recovery from a unit error. A programmatic round trip can verify semantics. Only observation of users can establish ease of use.

**Performance test.** Use the [GPU execution and scalability checks](biological-systems/gpu.md) to separate the cost of adding an abstraction from the cost of enabling more biology. For this branch, use the merge base of PR #17 as the earliest common baseline and its head as the incremental baseline. This choice makes regressions introduced before the branch visible.

| Comparison | Workload | What it isolates |
| --- | --- | --- |
| `a190413` → `c4f8ce4` → candidate | Unchanged [tumor–immune model](../examples/tumor_immune/model.yaml), [large fixed population](validation.md#reproduce-the-large-population-check) and a supported growing case | Cumulative cost for an original workload with new biology absent. Confirm each input is supported on each revision. |
| `c4f8ce4` → candidate | Same resolved chemistry models and numerical settings on each binary | Cost of a change to native execution for equivalent biology. Skip rebuilding if the native code and build inputs are unchanged. |
| Explicit vs concise authoring, same binary | Same plate, seed, readouts and resolved YAML | Model preparation, launch and analyst effort. Identical bytes are strong evidence of equivalent inputs. |
| Small profile vs mixed population | Sweep the fraction of complex cells, include zero and a rare minority. Test packed workspace widths just below, at and above 192. | Whether global scratch selection or divergence makes simple cells pay for complex cells. Compare against the same mixed workload on the reference binary. |

1. Follow the [repository performance checks](TODO.md#glioblastoma-validation). Alternate at least five matched runs per build on the same hardware after warm-up. Keep precision, compiler flags, capacity, duration and save settings fixed. Report raw paired times, medians and spread. Investigate loop regressions above 2% or process regressions above 3%. These are investigation triggers. If noise obscures the result, increase repetitions and report uncertainty.
2. Separate model resolution, native setup, simulation loop, capture, disk writes and analysis. Time with output disabled and with representative output. Report peak device memory, bytes per reserved slot and active cell, scratch bytes, maximum feasible capacity and kernel launches. For a pure authoring change, expect zero added device allocations, launches or per-cell branches.
3. Collect instrumented traces separately using `PHYSICELL_REPORT_PHASE_TIMES=1` and `PHYSICELL_REPORT_STATE=1` as in [storage cases](../tests/python/storage_cases.py). Use Nsight Systems for CUDA launches and transfers, Nsight Compute for the limiting kernel and separate SYCL measurements. Check register pressure and spills before attributing a slowdown to arithmetic. Keep profiling overhead out of timing comparisons.
4. Check exact IDs, event order, committed inventory transfers, resolved inputs and replay. Require identical scientific payloads for the same executable and unchanged execution path. For a changed numerical schedule, predeclare appropriate tolerances, refine timesteps and compare stochastic distributions across matched seeds. Preserve the prior evidence and reopen any broken control.

### Configuration probe

The following host-only probe tests the short case definitions above against the existing example builder. Run it from the repository root with Python 3.10 or newer, NumPy and PyYAML. It reads this document's YAML block so the test uses the same example that the reader sees. This is a prototype for the two synthetic profiles. A public reader would additionally need duplicate-key checks, provenance for edits and a documented schema.

```sh
PYTHONPATH=python:examples/flat_well python3 - <<'PY'
from dataclasses import replace
from pathlib import Path
import yaml
from physicell.study import WellStudy
from study_controls import perturbation

doc = Path("docs/biological-systems-brief.md").read_text()
fence = chr(96) * 3
example = yaml.safe_load(doc.split(fence + "yaml\n", 1)[1].split(fence, 1)[0])
base = WellStudy.from_yaml(Path(example["study"]))

def change(study, edits):
    values = dict(study.condition.parameters)
    for name, (value, units) in edits.items():
        if units != values[name].units:
            raise ValueError(f"Expected {values[name].units} for {name}")
        values[name] = replace(values[name], values=(value,))
    return replace(study, condition=replace(study.condition, parameters=values))

def render(study):
    models = {}
    for case in study.resolve():
        case.model.validate()
        assert case.key not in models
        models[case.key] = case.model.to_yaml().encode()
    return models

second = perturbation(base, "palbociclib")
for study, labels in [(base, example["cases"]), (second, ["reference", "closed"])]:
    original = render(study)
    for label in labels:
        explicit = study if label == "reference" else perturbation(study, label)
        actual = render(change(study, example["cases"][label]))
        assert len(actual) == 2 and actual == render(explicit)
        print(study.compound.name, label, len(actual), "matching native models")
    assert render(study) == original

for study, edits, error in [
    (base, {"activation": [0, "um/min"]}, ValueError),
    (base, {"influx": [-1, "um/min"]}, ValueError),
    (second, example["cases"]["no_activation"], KeyError),
]:
    try:
        change(study, edits)
    except error:
        continue
    raise AssertionError(edits)
PY
```

At `c4f8ce4`, the probe matched **ten native models** across five comparisons. Neither reference changed. It rejected the wrong unit, a negative permeability and an activation parameter absent from the second profile. GPU execution time, analyst usability and biological validity remain unmeasured by this probe.

## Rewritten prompt for the implementation agent

This prompt covers the analyst comparison in B1 and C2. Use [A0 and A1](biological-systems-implementation-plan.md#6-first-pull-request) to begin the underlying library work.

> On `feature/well-mechanisms`, make it possible for an analyst to distinguish blocked entry from blocked activation in one short, auditable experiment. Preserve full access to detailed biology and the performance of the existing PhysiCell core. Read AGENTS.md and this brief before changing code.
>
> Start with the existing flat-well controls. Freeze the actual native inputs and expected intermediate signals. Prototype named, unit-checked case overrides using existing profiles, then compare them with the current explicit workflow. Accept equivalent experiments through direct YAML and Python. Preserve sources, conflicts, unknowns and overrides. Give the analyst a preview showing the exact changes, affected mechanisms, matched wells, readouts and sampling times. Make complete resolved inputs exportable.
>
> Keep authoring and explanations in host preparation. Reuse the existing native representation where it preserves semantics. Do not add a general runtime interpreter, solver family or pathway-specific kernel to deliver this experiment. If the current representation loses a distinction, show the smallest failing pair and extend only the responsible operation.
>
> Use the second compound to demonstrate reuse and reject a parameter that no longer applies. Verify matched controls, shared inventories, downstream outcomes, invalid inputs, disabled behavior and replay. Check that researchers can change a model and explain the resulting difference. State which usability claims still require human testing.
>
> Prototype every consequential choice that an experiment can settle. For a suspected runtime bottleneck, first reproduce it on the original core or PR baseline as appropriate. Compare alternatives on the same inputs using the performance tests above. Recommend the simplest option supported by observed correctness, usability, memory and timing. Report contrary results and unmeasured claims. Keep decisions about preferred notation, acceptable tradeoffs and scientific scope with the project owner.
>
> Deliver one working comparison, a reproducible input diff, a trace from intervention to readout, regression tests and a performance report. Stop after demonstrating this capability across both compounds. Use any remaining limitation to define the next experiment.
