# 1. Cellular metabolism

[Plan index](README.md) · Supplies realized flux readouts for [growth regulation](growth.md) and [adaptation](adaptation.md).

The [metabolism examples](../../../examples/metabolism/README.md) and [settings reference](../../settings-reference.md#saturable-uptake) define the typed Python/YAML controls. The simulator supplies structural math and validation; callers supply named substrates, rates, thresholds, yields and couplings with units. No rate or substrate name is implied by the engine.

## Configuration and units

Give a phenotype a `Metabolism` value made of explicit optional controls:

- `uptake`: named substrate, `max_rate` fmol/cell/min, `half_saturation` in field concentration units, optional `hypoxic_uptake_factor` (>0, identity default) on the uptake entry only.
- `membrane`: named substrate with positive `kin`/`kout` in micron/min, optional initial concentration mM, lysis release fraction and ingestion transfer fraction (both default 0, explicit when used).
- `glycolysis`: explicit `glucose` and `lactate` field names and yield in [0,2] structural accounting for the named single-glucose law; optional explicit acid field/ratio and hypoxic yield. Use `conversions` for generic nonnegative substrate→product ratios.
- `conversions`, `oxidation`, `carbon_entry`, `biosynthesis`, `atp`: explicit stoichiometry, species, rates and field names as documented in [settings reference](../../settings-reference.md#reversible-lactate-exchange-and-oxidation).
- `share_voxel_response` and `support_footprint`: optional GPU path switches, default false.

```python
from physicell import Glycolysis, Metabolism, MichaelisMenten

cell.configure(metabolism=Metabolism(
    uptake=[MichaelisMenten(substrate="sugar", max_rate=4.0, half_saturation=0.1)],
    glycolysis=Glycolysis(glucose="sugar", lactate="product", lactate_per_glucose=1.5),
))
```

The compatibility requirement is explicit: field units must be `mM` or `uM`, time `min` and space `micron`. `max_rate` is fmol/cell/min; concentration in mM is converted with the voxel volume. One fmol per cubic micron is 1000 mM.

## Execution order and lifecycle

1. Parse and validate at the Python/YAML entry points: reject unknown/removed keys, unknown fields, invalid units, duplicate products/substrates, nonfinite or out-of-range inputs, and missing required dependencies.
2. Pack active uptake/membrane/release columns by substrate and cell type before device execution. Ordinary secretion and linear uptake/export run first. With support disabled, each voxel solves shared direct/membrane exchange with finite-supply scaling; with support enabled, the cell-volume support weights and one per-voxel positive-demand limit apply.
3. Apply releases from realized uptake (membrane consumption when the source uses a membrane pool), then carbon-entry reactions in order, then oxygen-coupled oxidation, then fixed-field faces. ATP and biosynthesis read the resulting realized flux row; hypoxia memory advances after transport. Disabled mechanisms allocate no columns and do nothing.
4. Store only the last realized rates for active cells; initialize/replace on seed, insertion and type change; preserve across relocation; split membrane pools once on division; clear dead/outside rates; preserve checkpoint state and archive column meaning.

## Verification

Examples and tests in `tests/test_metabolism.py`, `tests/test_validation.py`, `tests/test_coupled_switch.py`, `tests/test_support_exchange.py`, `tests/test_hybrid_3d.py` and the mechanism-specific reference tests cover default/no-op, toggles alone and together, invalid inputs, shared-supply budgets, nonzero positivity, membrane/oxidation/carbon-entry order, lifecycle transitions, snapshots and checkpoint restart, plus FP32/FP64 and multi-GPU parity where relevant.
