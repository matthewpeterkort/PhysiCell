# 1. Cellular metabolism

See the [HCT116 evidence review](metabolism-evidence.md) for the measurement sources, calibration split, and limits on what the assays can identify.

[Plan index](README.md) · Supplies measurements for [growth regulation](growth.md) and [adaptation](adaptation.md).

**Question.** With the same cells and kinetic parameters, how does nutrient depletion change with starting concentration, cell number and available volume?

## First delivery

The [working example](../../../examples/metabolism/README.md) implements saturable uptake and optional glucose-dependent lactate release. The [rule signals](../../settings-reference.md#cell-behavior-rules) expose realized uptake and release. The 11-day HCT116 comparison fails to predict glucose persistence and late lactate accumulation. Membrane transport, stored carbon, energy production and acid balance remain open.

Give a phenotype a `Metabolism` value containing a collection of uptake processes. Give each process a substrate, maximum rate per living cell and half-saturation concentration. Resolve each substrate name once. Parameter choices belong in human-cell examples, with units and provenance. Users can change them through the same class when authoring a cell type or editing an imported one.

```python
from physicell import Metabolism, MichaelisMenten

tumor.configure(metabolism=Metabolism(uptake=[
    MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092),
]))
```

Here the field is in mM, time in minutes and the maximum in fmol per cell per minute. [HCT116 measurements and model, Figure 2 and Table 1](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006469) report a glucose maximum of 7.12 × 10⁻¹⁷ mol per cell per second and a half-saturation of 92 µM. These are estimates from cultured human colorectal cancer cells. The oxygen maximum was measured separately. The oxygen half-saturation in that paper was assumed. The original study models the membrane and uses intracellular concentrations. The first delivery evaluates an effective uptake curve at local extracellular concentration. Quantify the error of that approximation before treating it as predictive.

1. Parse `phenotype.metabolism.uptake` with the existing [cell configuration](../../../src/config/cell/parse_cell_definitions.cpp). Reject unknown fields, ambiguous units, duplicate substrates, invalid kinetics and a competing linear uptake for the same cell type and substrate. An omitted block inherits. An explicit sequence replaces the inherited collection.
2. Pack by active substrate and cell type. Use the [transport phase](../../../src/simulation/population/transport.cpp) and the existing sorted voxel membership. After ordinary exchange and before fixed faces are restored, calculate demand from every live cell against the same local concentration. Share limited substrate across those cells. Expose the **realized** rate after competition. Existing exchange and non-metabolic cells retain their current behavior.
3. Store the most recent rate for each active nutrient and cell. Initialize new identities at zero. Preserve observations across slot moves and checkpoints. At a given time the rate describes the last transport step, so a subsequent death or division must not create a second consumption event. Include units and names in both snapshot layouts.
4. In a closed voxel, check that the integrated consumption equals the amount lost by the field. Test equal competitors, mixed types, empty or depleted voxels, death, division, insertion, sparse and dense grids, and restart. Compare to the integrated Michaelis–Menten solution while refining the timestep. For fixed faces include the replenishment in the balance.

## Further measurements and mechanisms

The [four-hour HCT116 check](../../../examples/metabolism/README.md#where-this-approximation-misses-the-measurements) shows that applying the published parameters directly to extracellular glucose overestimates depletion at low supply. First test whether an effective extracellular curve can predict concentrations excluded from its fit. Compare a membrane model on the same split using independently measured transfer rates where available. A poor fit by itself cannot identify the missing mechanism.

| Stage | Domain decision | Test before expanding |
| --- | --- | --- |
| Membrane transport | Represent finite membrane exchange and an intracellular pool explicitly when paired measurements support both. Distinguish net import from biochemical consumption. | Fit a concentration series, reserve a second starting concentration and report residuals against the extracellular approximation. |
| Energy and carbon | Partition measured flux among respiration, fermentation, biosynthesis and storage. Use substrate availability and measured yields to constrain carbon balance. Permit lactate import or export. | Compare oxygen consumption and lactate exchange independently. A flux of ATP synthesis and an ATP pool have different dimensions. Do not infer the latter from uptake alone. |
| Acidity | Model acid equivalents, buffering capacity and exchange with the medium. Derive pH from the selected buffer model. | Test a buffer titration and paired lactate and pH measurements. Do not assign a fixed pH per unit lactate. |

[Human lung tumor tracing](https://pubmed.ncbi.nlm.nih.gov/28985563/) motivates lactate use as a fuel. [Measurements of tumor pH regulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2740455/) motivate an independent acid balance. Neither supplies a complete set of rate constants for the HCT116 example.
