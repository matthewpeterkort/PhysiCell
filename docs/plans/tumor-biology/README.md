# Untreated human tumor biology

**Question.** Can one parameter set predict how an untreated human tumor grows, where cells stop cycling and where they die when nutrient supply changes?

The [longer-term goals](../../../GOAL_REAL.md) include treatment. Start here with untreated cells. A successful implementation reproduces a specified calculation. A successful biological model also predicts observations withheld from calibration. Report those results separately.

## Implementation order

Each row is independently reviewable. The links describe the inputs, state, execution order and tests. API sketches for later stages are proposals.

| Step | First deliverable | Evidence that would justify the next step |
| --- | --- | --- |
| 1. [Cellular metabolism](metabolism.md) | Configurable nutrient consumption with per-cell readouts | Predict glucose depletion from a second starting concentration |
| 2. [Growth regulation](growth.md) | Reversible arrest using the existing cycle | Predict the proliferating rim and necrotic core at a second oxygen level |
| 3. [Cellular adaptation](adaptation.md) | One cell-local memory of oxygen stress | Improve recovery predictions over an instantaneous response |
| 4. [Clonal evolution](evolution.md) | Track ancestry through real divisions and removals | Recover known clone sizes before adding heritable variation |
| 5. [Extracellular matrix](matrix.md) | Static fiber axes and alignment guiding motion | Predict the direction of invasion after rotating the matrix |
| 6. [Vascularization](vascularization.md) | Interior exchange with a prescribed perfused vessel map | Predict oxygen profiles at a second flow condition |

Metabolism and growth share a first benchmark. Adaptation needs a changing environment. Lineage tracking can proceed independently. Matrix and vessel maps can each start from measured geometry without waiting for a coupled tissue model.

The [coupled example](../../../examples/tumor_biology/README.md) exercises the first implementation of all six features in one model. Its timings and geometry are test inputs. The [human HCT116 comparison](../../../examples/metabolism/README.md#where-this-approximation-misses-the-measurements) documents the limits of the current uptake curve.

The first integration checks passed locally on the SYCL CPU test device. They cover restart across an oxygen switch, starvation, pressure-dependent cycle entry, vascular washout, lineage through division and ingestion, and the native Python entry point. The CUDA build passed model validation. Physical GPU execution and performance measurements remain pending. The current checkout audit, H200 runs, HCT116 comparison, and frozen melanoma benchmark results are recorded in [real-simul-record.md](real-simul-record.md), with per-feature tuning and evidence in the [feature map](feature-map.md). The active metabolism build-out objective is in the [metabolism goal](metabolism-goal.md), with oxygen adaptation tracked in the [adaptation goal](adaptation-goal.md).

## Keep one model description

1. Give cell properties a typed value on [`Phenotype`](../../../python/physicell/config.py). Use that same value in `CellType(...)`, detached reads through `cell.phenotype` and explicit edits through [`cell.configure(...)`](../../../python/physicell/model.py). Tissue geometry and supply schedules belong to the model. A parameter set belongs to the experiment.
2. Serialize through the current YAML path. Validate structure and units at input, resolve names to dense indexes during model preparation and pack only the requested state. The CLI, Python binding and `--validate` must agree. Existing XML imports keep working. Introduce XML spellings only where an upstream representation exists.
3. Keep equations independent of file formats and GPU vendors. Use the [existing Kokkos execution phases](../../engine-architecture.md#how-physicell-uses-kokkos). Keep cell-local quantities with cells, spatial fields with the mesh and graph connectivity with its graph. Define who writes each value and when another phase can read it.
4. Each new value needs a policy for creation, scheduled insertion, division, type change, death, ingestion, fusion, relocation, output and restart. Reuse the current lifecycle operations. A slot can change owner. Use persistent IDs for ancestry and event records.
5. Test each feature alone and with its nearest dependency. Exercise FP32 and FP64, compact and legacy snapshots, restart, shared voxels and multiple GPU partitions. Compare CUDA and SYCL against the same equations. Report the hardware actually tested.

## Evidence and performance

Record the tissue or cell line, culture conditions, units, fitted values, assumed values, missing measurements and dataset split beside each example. Distinguish patient measurements, patient-derived tissue outside the body and established human cell cultures. A culture fit alone gives no patient-level accuracy claim. Use human evidence for parameter values. Never silently transfer rates across species or cell lines.

For the first spatial benchmark, use the [human melanoma spheroid measurements](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010833) and [published data](https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation). Fit constant normoxia, hold out hypoxia, then reserve oxygen switches for adaptation. Measure outer, inhibited, hypoxic and necrotic radii in comparable equatorial sections. The published sections are endpoint samples. Compare independent spheroids at each time. Fit all biological parameters on the training conditions, including the cell line's uptake kinetics if needed.

Before fitting, freeze the readout definitions, replicate weights, acceptable errors based on experimental variability and a simpler comparison model. Report each held-out error with uncertainty across biological replicates. More random seeds reduce simulation noise but do not add experimental subjects.

Benchmark a disabled model, one active feature and the coupled model on the same hardware, seeds and input sizes. Separate model loading, simulation and snapshot time. Report bytes per slot and per voxel, peak memory and changes in work such as extra divisions. Include time for lineage event downloads, which run after phenotype or mechanics steps when ancestry tracking is enabled. Measure the cost of streaming those events with snapshots disabled.
