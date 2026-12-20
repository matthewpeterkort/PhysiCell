# 2. Growth regulation

[Plan index](README.md) · Depends on realized flux or [biomass production](metabolism.md) when a gate uses it.

## Configuration and state

Use the existing cycling–quiescent/live phase model as the source of truth for cycling. Keep death in the existing death models; do not add a second arrest flag.

`GrowthControl` multiplies the first-live-phase stochastic exit rate by optional gates:

- `MinimumSupply(substrate=..., half_response=..., source="concentration"|"uptake", power=...)`: substrate activation `x^p/(h^p+x^p)` using field concentration or realized metabolic uptake (fmol/cell/min); `uptake` requires configured `Metabolism.uptake`.
- `PressureInhibition(half_response=..., power=...)`: crowding factor `1 - pressure^p/(h^p+pressure^p)` using the existing pressure signal and its units.
- `MinimumBiomass(half_response=..., power=...)`: `biomass_produced^p/(h^p+biomass_produced^p)` using the existing biosynthesis readout in fmol biomass/cell/min; requires `Metabolism.biosynthesis`.

```python
cell.configure(growth=GrowthControl(
    nutrient=MinimumSupply(substrate="oxygen", half_response=oxygen_half),
    crowding=PressureInhibition(half_response=pressure_half),
    biomass=MinimumBiomass(half_response=biomass_half),
))
```

All half-responses and powers are explicit positive caller inputs in the units above. The phenotype step evaluates gates after transport, using the current realized flux and preceding mechanics pressure, and applies the entry rate once. The first live phase must have one stochastic exit; gate multipliers compose after any cycle-entry rule multiplier. Omitted or empty controls preserve baseline entry; fixed-duration transitions are rejected for gating.

## Lifecycle and verification

New daughters and type-changed cells start from their destination cycle configuration; relocation preserves cycle state; death uses separate death models. Tests cover limits, combined factors, power, invalid/missing dependencies, disabled/default equality, division, restart, precision and GPU compatibility. Benchmark controls on the same hardware, seeds and input sizes as the [README](README.md#performance-checks) describes.
