# 2. Growth regulation

[Plan index](README.md) · Depends on [nutrient measurements](metabolism.md) when growth uses metabolic flux.

**Question.** At what depth do living cells stop dividing, and do they resume when crowding or nutrient limitation is relieved?

## Configuration and state

Use the existing [cycling–quiescent model](../../../src/cell_model/standard_models.cpp). Its live phase is the source of truth for whether a cell is cycling. Keep death in the existing death model. Adding a second `is_arrested` flag would allow contradictory answers.

The Python value describes which inputs limit the rate of entering the cycle. A nutrient gate has a half-response in the field's units. A pressure gate uses the simulator's pressure signal, which requires calibration against physical stress. The gates multiply the baseline exit rate from the first live phase. That phase needs one stochastic exit.

```python
tumor.configure(growth=GrowthControl(
    nutrient=MinimumSupply(substrate="oxygen", half_response=oxygen_half),
    crowding=PressureInhibition(half_response=pressure_half),
))
```

## Delivery

1. Build a control using existing [behavior rules](../../settings-reference.md#cell-behavior-rules) and a measured baseline cycle time. Map the configured entry transition to the correct live phase. Expose current phase and elapsed phase time as read-only inputs where required.
2. Use the existing rule compiler when it can represent the response exactly. If experiments require independent multiplicative gates, evaluate one explicit, bounded multiplier on the baseline rate. Reject a second writer to the same transition. A fixed-duration transition needs an explicit pause policy before it can be gated.
3. Read the latest nutrient state and the preceding mechanics pressure at a phenotype update. Apply the entry rate once. Cells already cycling finish according to the chosen cycle. Use separate measured necrosis rules. Keep arrest reversible and do not infer death from a low cycling fraction.
4. Measure division events, live phase fractions, cell volume, pressure and depth in the spheroid. Use [snapshots](../../../python/physicell/snapshot.py) for section measurements and the [lineage event stream](evolution.md) when available.

## Acceptance

- In a uniform well-fed population, recover the configured cycle-time distribution. In paired tests vary nutrient supply at fixed packing and packing at fixed supply. Show arrest, release and ongoing death behavior independently. Check timestep refinement.
- Reproduce [the spheroid section definitions](https://elifesciences.org/articles/73020) before comparing to imaging. An observed G1 cell alone does not prove sustained arrest. Compare simulated phase profiles to the marker-based analysis.
- Test pressure regulation separately against [compression and release experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC4213738/). Reject a model that fits only outer radius while the internal regions move in the wrong direction. Report comparisons with nutrient-only and pressure-only controls.
