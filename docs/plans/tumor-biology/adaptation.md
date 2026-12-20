# 3. Cellular adaptation

[Plan index](README.md) · Consumed by uptake scaling and phenotype rules.

## Configuration and state

`HypoxiaResponse` defines one bounded scalar memory per participating cell:

```python
cell.configure(adaptation=HypoxiaResponse(
    oxygen="oxygen", threshold=oxygen_threshold,
    induction_time=induction_minutes, recovery_time=recovery_minutes,
    initial=initial_memory,
))
```

`oxygen` names the field; threshold uses that field's units; induction and recovery times use simulation time units and must be positive; `initial` is in [0,1]. Below threshold the memory approaches one with the induction time constant; at or above threshold it approaches zero with the recovery time constant. The update is the exact exponential for the interval constant input. The scalar is intensive and is not a measured protein concentration.

The configured oxygen field must be distinct from release substrates when a hypoxic conversion or glycolysis yield is active. `phenotype.metabolism.uptake[].hypoxic_uptake_factor` is the single multiplier for uptake scaling; it is inert at one and requires `adaptation` when non-one. A removed `glycolysis.hypoxic_uptake_factor` key is rejected in both Python and YAML readers.

## Ordering and lifecycle

Boundary changes update already fixed faces at the scheduled diffusion step. After transport, hypoxia memory advances over the elapsed transport interval before the next phenotype read; a short low-oxygen interval still counts and time zero is not integrated. Seed/insert starts at `initial`; same-type division copies intensive memory; relocation preserves it; death stops updates; type change resets to the destination `initial`; ingestion does not transfer the target's memory. Snapshots expose the scalar and rule input `hypoxia memory`; checkpoint/restart preserves it.

## Verification

Tests cover exact pulse/recovery, identical final oxygen with different histories, disabled/zero memory, boundary schedule timing, checkpoint across a switch, interval refinement, lifecycle transitions and GPU/precision parity. A zero-factor uptake control must leave unreached fields and ordinary non-metabolic cells unchanged.
