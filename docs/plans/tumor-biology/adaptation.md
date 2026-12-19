# 3. Cellular adaptation

[Plan index](README.md) · Builds on [growth regulation](growth.md).

**Question.** Do two cells at the same oxygen concentration behave differently because one experienced prolonged hypoxia?

## Configuration and state

Start with a bounded, reversible stress signal. Use one concentration threshold, an induction time and a recovery time, all supplied by the experiment. The proposed API separates the input history from its consequences.

```python
tumor.configure(adaptation=HypoxiaResponse(
    oxygen="oxygen", threshold=oxygen_threshold,
    induction_time=induction_minutes, recovery_time=recovery_minutes,
))
```

The state is one scalar per participating cell in [resident storage](../../../src/simulation/population/storage/columns.h). Its value ranges from zero to one. During low oxygen it approaches one with the induction time constant. During adequate oxygen it approaches zero with the recovery time constant. Use the exact exponential update for a constant input over an interval. A separate rule can consume the resulting signal. The state represents a testable memory hypothesis. It cannot be interpreted as a measured protein concentration.

## Delivery

1. Define a model-level, piecewise-constant external concentration schedule using simulation time, a named substrate and a boundary region. Resolve times against the diffusion clock, reject conflicting changes and save the schedule cursor in the checkpoint. Use the [existing step order](../../../src/engine/run.cpp) and keep cell insertion independent.
2. Integrate exposure over elapsed transport intervals before the next phenotype read. A short exposure between two phenotype updates must still count. Do not integrate a fictitious interval at time zero.
3. Start new cells at a declared baseline. Copy the intensive state on same-type division, preserve it through relocation and stop updates on death. Require an explicit mapping for a different response on type change or fusion. Never transfer the engulfed cell's stress through ingestion.
4. Expose the scalar in snapshots and as a rule input. Test an effect on one downstream target at a time. Only add more state if a one-variable model fails a measured recovery curve.

## Acceptance

Check exact pulse and recovery curves, identical final oxygen with different histories, zero-length pulses, checkpoint at a switch and interval refinement. The memoryless control sees the same final field.

Use [Murphy et al.](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010833) to test reoxygenation. Fit response times on one switch protocol and predict another. Score recovery of proliferation and core position separately. If a necrotic core moves, check mechanics and clearance before attributing the displacement to cellular memory.
