# Protein synthesis in a flat well

The [example](../examples/flat_well/protein_study.py) offers two protocols.
Use the [single-founder study](#follow-daughters-through-replication)
to check sustained renewal. The short depletion study starts with four cells
in different cycle states. It compares a vehicle well with an exposed well
on the same starting population. Each receives fresh medium at minutes 10
and 60, followed by drug-free medium at minute 120. Follow-up ends at minute
240. All values are synthetic. They exercise the model and carry no claim
about the response of a particular cell line.

## Run the pair

Use a built CLI and a new output directory. The following command uses CUDA.
For SYCL, specify the corresponding backend and executable.

```sh
export PYTHONPATH=python
python examples/flat_well/protein_study.py build/protein-pair \
  --run-pair --compound gemcitabine --executable ./project_gpu \
  --backend cuda --revision "$(git rev-parse HEAD)"
```

Open `gemcitabine/predictions.csv` for counts and phase fractions. Under
each well and seed directory, inspect the following files together.

| File | What to look for |
| --- | --- |
| `protein_material.csv` | Cumulative synthesis, maturation, free and selective turnover, recovered and lost residues, ATP use, recharge and unpaid maintenance. The carrier total includes ATP and ADP in surviving and removed rows. |
| `bath.csv` and `exchanges.csv` | Amounts in fmol. Each inventory should close across extracellular, cellular, cleared, discarded and removed material. |
| `material.csv` | Precursor pools, complexes, DNA incorporation and individual reaction extents. |
| `lifetimes.csv` | Separate times of origin firing, S entry, incorporation, division and loss. Follow cell ID together with generation across a division. |

For the second compound use `--compound palbociclib`. Omit the compound
flag to run both. The example retains the original synthetic cell profile's
observation-only apoptosis setting. A cleavage readout alone will never
cause a death in these pairs.

## Isolate the supply routes

Replace `--run-pair` with `--run-matrix` to run all eight pairs per
compound. The directory name records which inputs are enabled, for example
`P1C0A1` has protein and adenylate renewal enabled and CDP renewal disabled.

| Switch | Intervention | Intermediate observation |
| --- | --- | --- |
| P | Enable synthesis of CDK2, CDC7 and RNR. Keep starting pools, turnover and background demand fixed. | Compare synthesis extents and mature amounts. Check MCM phosphorylation and origin firing separately, since another firing route can remain active. |
| C | Open inward transport of the CDP precursor. | Its conversion spends ATP. Follow CDP through dCDP to dCTP and then into DNA. |
| A | Open inward transport of the adenylate precursor. | Activation spends ATP and returns ADP. A separate reaction releases an additional ADP from the imported material. Recharge alone preserves the total number of carriers. |

These controls keep a finite initial supply. A switch that stops new
production can leave its product available for some time.

## Follow daughters through replication

```sh
PYTHONPATH=python python examples/flat_well/protein_study.py build/generations \
  --run-generations --compound gemcitabine --executable ./project_gpu \
  --backend cuda --revision "$(git rev-parse HEAD)"
```

All eight wells start with one G1 cell, zero CDC7, zero phosphorylated
MCM and the same seed. Each well receives a finite 10 nL bath and fresh
vehicle medium at minutes 60 and 720. Follow-up ends at minute 5190.
The compound selects the reaction network. Every dose here is zero.
The original 240-minute case remains available through `--run-pair` and
`--run-matrix` for studying depletion and washout.

In each directory use `lifetimes.csv` to follow the founder and daughters
by ID and generation. Read `origin_min`, `s_entry_min`, `synthesis_min`,
`s_exit_min` and `division_min` in order. A blank event is unobserved.
`cell_readouts.csv` records volume, free pools, phosphorylation and
replication progress. Use the material ledgers to include bound partners.

The A100 FP32 check with seed 17 and revision 1 of the epithelial profile
produced these synthetic results over 1440 minutes. Revision 2 adds the
[G1 commitment mechanism](au565-daughter-state-audit.md#test-reversible-g1-entry-in-a-two-daughter-well),
which changes the timing of DNA synthesis and division.
Both settings of adenylate renewal gave the same division times.

| Protein renewal | CDP precursor entry | First division (min) | Daughter divisions (min) | Highest generation |
| --- | --- | --- | --- | --- |
| Off | Closed | None | None | 0 |
| On | Closed | None | None | 0 |
| Off | Open | 1024 | None | 1 |
| On | Open | 589 | 982 for both | 3 |

The founder and both daughters need 12.255 fmol of nucleotide for three
rounds. The initial free CDP is only 0.1 fmol. Each complete bath supplies
1,000 fmol of precursor before disposal and uptake limits. The
[integration test](../tests/python/integration/test_protein_synthesis_run.py)
checks actual conversion, inventories and a restart during daughter replication.
Doubling and quadrupling chemistry substeps retained these division times.
Halving the transport step shifted the first two division times to 589.5
and 983.5 min. The starting ATP and ADP can support recharge without new
adenylate under these conditions.

Use `generation_study(early_only=True)` to isolate CDC7-dependent firing.
With `maturation_rate=0`, the immature form accumulates and the early
route cannot fire. The standard experiment also allows cyclin A–CDK
to initiate replication. The isolated case tests initiation only.

## Export editable models

```sh
PYTHONPATH=python python examples/flat_well/protein_study.py build/protein-inputs \
  --suite all --executable ./project_gpu
```

This validates the generated model YAML without running the wells. The
manifest and `cases.csv` identify each pair. Use `--suite controls` for
amino acid or fuel withdrawal, shared or target-specific inhibition,
background competition, recycling, maturation and maintenance feedback.
The inhibitor starts in a named intracellular pool. No transport or
clearance is assumed for it. The fuel withdrawal cases restore supply at
minute 60. Blocking maturation leaves synthesis active and retains the
immature product. The amino acid withdrawal pair disables turnover in
both arms to remove recycling as an alternative supply.

Use `--size-basis total` to explore scaling by total volume with independent
growth. The default example maps net incorporation of the bulk protein
to solid volume. The [cell profile](../examples/flat_well/protein_profile.py)
charges all twelve synthesis targets, including p21, BH3, EMI1, cyclin A
and the effective cyclin D kinase complex, to one budget. The synthetic
cost is four ATP equivalents per residue. Cyclin A and CDK2 bind from
their free pools. Selective turnover preserves partners and recovers
the configured residue fraction. The short example now uses these same
costs, so earlier numerical results can change. The shared and selective
inhibitor pairs use a nutrient-rich formulation to expose the effect
of the capacity limit. See the [settings reference](settings-reference.md#cell-level-protein-synthesis).
