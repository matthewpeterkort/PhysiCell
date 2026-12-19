# Vary immune cell behavior within one type

How much damage does a tumor cell retain after 30 minutes beside a CD8 cell? The [model](model.yaml) uses six isolated pairs. Each pair occupies one horizontal row in [cells.csv](cells.csv), with the tumor listed first. All CD8 cells share one cell definition.

Run from the repository root with a GPU build.

```sh
./project_gpu --validate examples/immune_heterogeneity/model.yaml
./project_gpu examples/immune_heterogeneity/model.yaml --snapshots on --run-dir output/pairs
```

Or use Python with a native backend installed.

```python
from physicell import Model

model = Model.from_yaml("examples/immune_heterogeneity/model.yaml", input_root=".")
run = model.simulate(output_dir="output/pairs-python", snapshots=True)
final = run.final_snapshot
print(final.cell_column("attack_total_damage_delivered")[1::2])
print(final.cell_column("damage")[::2])
```

| Pair | CD8 damage per minute | Tumor repair rate per minute | Damage delivered | Damage retained |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.01 | 0.01 | 0.30 | 0.260 |
| 2 | 0.03 | 0.01 | 0.90 | 0.780 |
| 3 | 0.01 | 0.05 | 0.30 | 0.158 |
| 4 | 0.03 | 0.05 | 0.90 | 0.475 |
| 5, target recognition disabled | 0.03 | 0.01 | 0 | 0 |
| 6, attacker initiation disabled | 0.03 | 0.01 | 0 | 0 |

Compare pairs 2 and 4. The attackers deliver the same amount. The faster-repairing target retains less. In pair 5, the target has zero `immunogenicity to CD8`. In pair 6, the attacker has zero `attack tumor`. Both settings prevent new attacks.

This is a controlled mechanism check. The cells stay in contact and the initiation rate of 2 per minute guarantees re-engagement on the next half-minute mechanics step for recognized targets. Division and death are disabled so the same pairs remain visible. The rates are illustrative. Estimating them for a tissue requires measurements of engagement, injury and recovery.

For a population without measured single-cell rates, add a distribution under the CD8 cell definition. This example replaces the CSV damage rates and keeps the other inputs.

```yaml
initial_parameter_distributions:
  distributions:
    - {behavior: attack damage rate, type: Uniform, min: 0.01, max: 0.03}
```

See [initial values and rule precedence](../../docs/settings-reference.md#individual-attack-and-recognition-settings).
