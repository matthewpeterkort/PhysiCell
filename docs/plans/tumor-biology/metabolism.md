# Cellular metabolism

[Plan index](README.md) · [Working example](../../../examples/metabolism/README.md) · [Settings and units](../../settings-reference.md#saturable-uptake)

A cell type can have no uptake, uptake alone, or uptake with membrane exchange or product release. Assign a `Metabolism` to a phenotype. Each configured source names a field and specifies `max_rate` in fmol/cell/min and `half_saturation` in field units. Omitting the block allows inheritance. An empty `Metabolism()` clears it.

## One exchange step

1. The field supplies local concentrations. Each active uptake curve requests a rate. Competing cells share the amount available in their voxel.
2. A configured membrane uses the extracellular concentration and the intracellular pool. Net transport and intracellular consumption can differ.
3. Product release uses realized consumption. A named glycolysis reaction has a bounded yield. Generic conversions have explicit nonnegative yields.
4. [Adaptation](adaptation.md) updates exposure memory for subsequent steps. [Growth](growth.md) can read realized uptake when selected.

## Verification

Check a finite supply with two consumers, compare enabled and disabled paths, and resume across the oxygen switch. Compare field amounts, pool amounts and release rates in consistent units. Verify division, removal and relocation by stable cell ID.
