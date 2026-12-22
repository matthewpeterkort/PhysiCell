# Run a fork response comparison

Use a fixed plate to compare cell histories under vehicle and 10 nM gemcitabine. These are numerical controls. The enzyme concentrations, rates, stoichiometric costs and chromatin occupancies are synthetic. The [plan](flat-well-stress-response-plan.md) cites the evidence for each proposed mechanism.

For the newer transport, fork, repair, checkpoint and withdrawal controls, see [damage response](damage-response.md).

## Run the two profiles

Set `SOURCE` to the directory containing the Gross concentration table and `CLI` to the absolute path of your built executable. Use a new output directory per run. Select `xpu` for a SYCL build.

```bash
export PYTHONPATH="$PWD/python:$PWD/examples/flat_well"
base=examples/flat_well
python "$base/variation.py" "$SOURCE" "$base/variation_plate.csv" results/response \
    --challenge stress_response --arm lognormal-empirical --seed 17 \
    --executable "$CLI" --backend cuda
python "$base/variation.py" "$SOURCE" "$base/variation_plate.csv" results/renewal \
    --config "$base/stress-renewal.yaml" --challenge renewal \
    --arm lognormal-empirical --seed 17 --executable "$CLI" --backend cuda
```

Repeat with seeds 29 and 41 or omit `--seed` to request all three. The plate seed stays at 29. The second command changes the mesh, starting pools, partition and protein renewal together. For a single change, repeat the second command with one of `--control no_polh_production`, `--control no_protector_production` or `--control no_recruitment`. These controls start at plating. Each comparison must use the same plate hash and simulation seed.

Check `outcomes.csv` for eligible counts, endpoints at daughter age 48 h and events by the end of the protocol. Follow a lifetime by cell ID and generation in `lifetimes.csv`. Use `cell_readouts.csv` for fork fluxes and pools, `channels.csv` for imaged reporter ratios and `first_differences.csv` for the first observed split between sisters. The first sample after birth can already be positive. That observation cannot establish a crossing time.

## Configure replication

Use `phenotype.intracellular_chemistry.replication.forks`. Each route requires `recovery`. Omit an optional route to keep the ordinary path. For a paired intervention with the same output schema, set its entry coefficient to zero. Python exposes the same field names on frozen dataclasses.

| Record | Example input | Readout |
| --- | --- | --- |
| `ForkTolerance` | [Terminal extension](../examples/flat_well/profiles/components/terminal-extension.yaml) | `fork_recruited`, `fork_engaged`, `fork_bypass_bp`, `fork_bypasses`, `fork_aborts` |
| `ForkRepriming` | [Repriming](../examples/flat_well/profiles/components/repriming.yaml) | `fork_gaps`, `fork_filled`, `fork_inherited` in bp |
| `ForkRemodeling` | [Fork protection](../examples/flat_well/profiles/components/fork-protection.yaml) | `fork_reversed`, `fork_protected_count`, `fork_restored`, `fork_degraded`, `fork_resynthesized` |
| `ChromatinLocus` | [Expression memory](../examples/flat_well/profiles/components/expression-memory.yaml) | Accessible, reversible and persistent fractions per locus and actual message flux |

```python
from dataclasses import replace

cell = model.get_cell_type("epithelial")
chemistry = cell.phenotype.intracellular_chemistry
replication = chemistry.replication
forks = replication.forks
blocked = replace(forks.tolerance, recruitment_per_mM_min=0)
cell.configure(intracellular_chemistry=replace(
    chemistry, replication=replace(replication, forks=replace(forks, tolerance=blocked))))
```

The fork owner advances expected cohort sizes. An analog-blocked front can undergo funded excision, engage a polymerase, reprime, reverse or collapse. Extension preserves incorporated analog. The mean tract length sets the return rate for polymerase-bound fronts. Bound fronts stay in the stalled count until return. The extension regulator can represent dependence on a second enzyme. Only the recruited polymerase has explicit occupancy.

A skipped tract reserves template length. `exit_policy: block` requires payment in S. `carry` divides unpaid length equally between daughters and prevents the next initiation until repair. Post-reaction bases pay for gap filling, resynthesis, extension, ordinary copying and excision in that order. This ordered approximation can affect results when substrate is scarce. Remodeling selects one stall class and uses a bounded aggregate current-round tract. Exposed tracts draw on the configured nuclease budget before terminal repair. Products for all configured bases must preserve their inventories. There is no sequence-level tracking of analog positions. Use `Snapshot.well_material_fmol()` to include sub-resolution balances. Older checkpoints that lack the new enabled-state format require a fresh run.

Set `label_at_min` to mark moving fronts during S. Compare `pulse_first_stops`, `pulse_first_resumed`, `pulse_repeat_stops` and `pulse_new_origins` directly across images. Sparse snapshots cannot reconstruct those events from total stalled counts. Pulse labels and cumulative route counts reset on division.

## Test sustained withdrawal

```bash
python "$base/multigeneration.py" "$SOURCE" results/withdrawal \
    --config "$base/withdrawal.yaml" --executable "$CLI" --backend cuda
```

The [challenge](../examples/flat_well/withdrawal.yaml) removes mitogen, restores it at minute 4,320 and follows the cells for seven more days. Inspect the phase at restoration before interpreting any G1 response. `WithdrawalObservation` compares sampled intact DNA over the pulse, records native entry and division, and counts the deepest viable descendant generation present at follow-up. A positive pulse alone cannot satisfy the descendant criterion. The classifier never writes a cell state. The [two-cell mediator example](../examples/flat_well/withdrawal-mediator.yaml) separately tests secretion, exchange and receptor activation.
