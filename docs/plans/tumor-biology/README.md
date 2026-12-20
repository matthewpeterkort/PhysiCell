# Tissue feature roadmap

Use the [coupled example](../../../examples/tumor_biology/README.md) to exercise cell and field behavior together. Model authors supply substrate names, rates, thresholds, yields and couplings with units. The simulator validates inputs, advances the shared fields and accounts for the resources each cell receives.

| Step | Detail | Primary controls |
| --- | --- | --- |
| 1. [Cellular metabolism](metabolism.md) | Saturable uptake, membrane exchange and product release | `Metabolism`, `MichaelisMenten`, `MembraneExchange`, `Glycolysis`, `Conversion` |
| 2. [Growth regulation](growth.md) | Nutrient and pressure responses | `GrowthControl`, `MinimumSupply`, `PressureInhibition` |
| 3. [Cellular adaptation](adaptation.md) | Bounded oxygen-exposure memory with separate induction and recovery | `HypoxiaResponse`, `hypoxic_uptake_factor` |
| 4. [Clonal evolution](evolution.md) | Stable-ID ancestry and event tracking through divisions, losses and removals | `track_lineage` |
| 5. [Extracellular matrix](matrix.md) | Static fiber axes with explicit contact guidance | `FiberMatrix`, `ContactGuidance` |
| 6. [Vascularization](vascularization.md) | Prescribed perfused vessel segments exchanging named substrates | `PerfusedVessels`, `VesselExchange` |

The [feature map](feature-map.md) summarizes ownership, ordering, lifecycle and verification limits. [Settings reference](../../settings-reference.md) documents the complete typed Python and YAML controls and units.

## Keep one model description

1. Give cell properties a typed value on [`Phenotype`](../../../python/physicell/config.py). Use the same value in `CellType(...)`, detached reads through `cell.phenotype` and explicit edits through [`cell.configure(...)`](../../../python/physicell/model.py). Tissue geometry and supply schedules belong to the model; biological inputs belong to the caller.
2. Serialize through the YAML path. Validate structure, units, required coefficients and removed keys at input; resolve names to dense indexes during preparation and pack only requested state. The CLI, Python binding and `--validate` must agree. Existing XML imports keep working.
3. Keep equations independent of file formats and GPU vendors. Use the [existing Kokkos execution phases](../../engine-architecture.md#how-physicell-uses-kokkos). Keep cell-local quantities with cells, spatial fields with the mesh and graph connectivity with its graph. Define who writes each value and when another phase can read it.
4. Each value needs a policy for creation, scheduled insertion, division, type change, death, ingestion, fusion, relocation, output and restart. Reuse current lifecycle operations. A slot can change owner; use persistent IDs for ancestry and event records.
5. Test each feature alone and with its nearest dependency. Exercise FP32 and FP64, compact and legacy snapshots, restart, shared voxels and multiple GPU partitions. Compare CUDA and SYCL against the same equations and report the hardware actually tested.

## Performance checks

Benchmark a disabled model, one active feature and the coupled model on the same hardware, seeds and input sizes. Separate model loading, simulation and snapshot time. Report bytes per slot and per voxel, peak memory and changes in work such as extra divisions. Include time for lineage event downloads when ancestry tracking is enabled, and the cost of streaming events with snapshots disabled.
