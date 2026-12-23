# Replaying a multigeneration flat-well assay

The [diagnostic recipe](../examples/flat_well/multigeneration.yaml) compares mechanisms in paired vehicle and 10 nM gemcitabine wells. Its population starts with 64 founders on a density-scaled tile, seed 17, one mixed voxel and an assumed 0.8 mL full-well fill. This is a numerical experiment. The [Gross single-agent AU565 protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) starts with 25,000 cells, uses four imaging locations and three biological replicates. Neither the reduced geometry nor the synthetic kinetics establish biological agreement.

## Run it

Use the [Gross input files](gross-inputs.md) with the original concentration table and control durations. From the repository root, choose a new output directory and run the following on a compute node.

```sh
PYTHONPATH=python python examples/flat_well/multigeneration.py "$SOURCE" "$OUTPUT" \
  --control-durations "$SOURCE/CCDurations.xlsx" --executable ./project_gpu --backend cuda \
  --arm renewal --arm responsive --arm four_base --arm shared_feedback
```

Omit the arm flags to run every comparison. Use `--frozen-plate /path/to/plate.csv` in place of the duration file to reuse a specific preparation. Without either option the tile starts entirely in G1. When generating the control mixture the runner samples paired control durations and uniform ages, writes the plate once and reuses it across arms. Replaying a measured plate preserves the supplied rows, including supported volume and molecular overrides. Plating state, attachment losses and their correlations remain unknown for the reporter line.

The recipe accepts optional `simulation_seeds` for repeats on the same plate. The plating seed controls sampling. Change `plated_density_factor` to scale area and volume together at fixed count, then generate a new plate for that density. An arm's `depth_factor` changes only volume. Use `medium` rows with `time_min` and a `fresh_nM` mapping to override specific fields during existing medium exchanges. The example exchanges at plating minutes 1,440 and 4,320. For each arm the [runner](../examples/flat_well/multigeneration.py) retains the resolved YAML, native command log and input hashes. Temporary snapshot storage is optional. The CLI can replay the resolved model with the referenced cell CSV.

## Interpret the output

- `cycle_summary.csv` follows immediate daughters of cells present at dosing, born by exposure hour 47. It reports native incorporation by age 12 h, valid HDHB images, first positive images, subsequent observed crossings, S exit, division and death by age 48 h. Whole-well live count and total deaths use the full horizon. The birth-selected denominator can change across arms.
- `generations.csv` includes every lifetime, including censored ones. Generation zero identifies plated or inserted founders. `still_in_s` counts a lifetime in S at the horizon. A short observation window can also produce that outcome.
- `fate_by_generation.csv` separates deaths in eligible and other lifetimes and separates the age cutoff from the end of imaging. Run both members of a `restoration_pairs` entry together to produce a matched G1 table. The match requires identical recorded cell measurements and ancestry immediately before the indicated exchange. Times in that table are minutes since the exchange.
- `transitions.csv` records native event times and selected scalar values on the last frame before and first frame at or after each event. A blank means that lifetime has no eligible frame. The mother ends at division. Reusing its numeric ID starts a new lifetime with a new generation. Compare a maternal pre-division frame with **both** first daughter frames. Reaction and growth between images can change amounts. These frames cannot prove instantaneous partition.
- `channels.csv` preserves nuclear and cytoplasmic readings. The example threshold uses a synthetic nuclear-to-cytoplasmic ratio. First-positive images lack a measured crossing time. A phase proxy and an optical call do not determine when the first nucleotide was incorporated.
- `bath.csv`, `gas_transfer.csv`, `protein_material.csv` and `cell_readouts.csv` distinguish chemical inventories, signed surface exchange, protein costs and instantaneous rates. Use current-round replication progress for newly copied DNA.

## Configuring a different model

Use [typed chemistry](../python/physicell/chemistry.py), [protein production](../python/physicell/protein.py) or the equivalent direct YAML. All of these controls are optional.

| Input | Behavior and constraints |
| --- | --- |
| `generation` on a reaction or protein production | Select one nonnegative generation with `track_lineage: true`. A phase selector must also match. Production selection leaves turnover and maturation intact. Omission applies in all generations. |
| `intracellular_chemistry.division_partition` | `fixed_fraction` preserves the existing grouped split: a dimensionless fraction in [0,1] goes to one randomly oriented sister and the other gets the remainder. `empirical` supplies joint `shares` rows, each mapping every pool to its share; one row and one orientation are drawn for a birth. `binomial` accepts one independent, whole-count internal pool with no continuous reactions or replication, synthesis or apoptosis use; its integral molecule count is split with p=0.5 at the current equal-volume division. New modes use stable name-keyed draws. Leave the list empty for equal shares. Keep reporters, shared resources, structural volume and helicase unloading with their owners. |
| `replication.forks.origin_licensing.limit_loading` | True makes the origin count a physical loading capacity. One loading reaction can consume only enough MCM and ATP to fill the available sites. False retains the original reserve above the usable site count. |
| `molecular_checkpoint` | Alongside fork-driven entry the gate may act on the next nondividing transition out of the replication exit phase. The gate reads internal concentration in mM. Forks retain control of S entry and completion. See the [G2 example](../examples/flat_well/profiles/components/g2-recovery.yaml). |
| `protocol.gas_transfer` | Use a list of [GasTransfer](../python/physicell/study.py) records. For each non-dose gas set `substrate`, `equilibrium_nM`, `velocity_um_per_min` and `interval_min`. Intervals align with saved frames, physical exchanges and the horizon. Omission or zero velocity preserves the closed well. |
| `observation.transition_readouts` | Select scalar snapshot column names. Omission avoids the additional event table. |

Gas exchange uses a mixed-layer approximation. Each interval starts after the image and any physical medium replacement. For depth h, transfer velocity k and interval Δt, the fraction approaching equilibrium is 1 − exp(−kΔt/h). The study composes this with a simultaneous physical replacement in a single native field update. The gas ledger separates the signed transfer from liquid addition and discard. Only the existing medium cursor needs checkpointing. Refine the interval and compare against measured cell-layer concentrations before using this approximation for a depth-sensitive experiment.

## What changed

ARC jobs 11804685, 11804692, 11804703 and 11804718 tested the following distinctions. All reported results use one seed. No rates were fitted to the paper.

- **Energy competition.** The opening ATP concentration controls the dCDP phosphorylation request. Unregulated bulk translation can consume newly recharged ATP while the opening amount stays near zero. A [synthetic ATP response](../examples/flat_well/profiles/components/energy-responsive-translation.yaml) reduces bulk demand as free ATP falls. At 95.5 h after dosing the median number of active forks among untreated cells in S rose from 0.0066 to 4,941. The original and responsive profiles respectively produced 255 and 510 divisions among 512 generation-three lifetimes. Doubling chemistry substeps gave 767 and 1,323 live cells at the end compared with 767 and 1,324. Raising carrier turnover alone produced 1,022 live cells but dCTP production again approached zero. [Native allocation checks](../tests/cpp/test_molecular_checkpoint.cpp) include an independent integration limit and reversed reaction order.
- **Supply feedback.** With [four required bases](../examples/flat_well/profiles/components/four-base-supply.yaml) and dATP inhibition only in CDP reduction, free dATP accumulated to 1,485 fmol across the vehicle at dosing. Applying [shared feedback](../examples/flat_well/profiles/components/shared-rnr-feedback.yaml) to the other three precursor supplies reduced that amount to 18.7 fmol. The vehicle reached 1,307 versus 79 live cells. This is a reduced pathway model. The external precursor supplies omit explicit upstream enzyme competition and substrate-specific allostery. The [human RNR structure](https://pubmed.ncbi.nlm.nih.gov/29460780/) supports a mechanism for inhibition, without identifying a rate in this line.
- **Lineage and measurement.** With ATP-sensitive translation, restricting E2F synthesis to founders yielded 174/254 vehicle daughter divisions by 48 h. Generation one alone yielded 225/230, every generation yielded 254/254 and disabling the source yielded 0/102. The cohorts differ. In the combined inheritance arm, 198/254 daughters were first seen positive and the remaining 56 crossed later. All 254 began copying by 12 h.
- **Treatment.** With shared feedback the drug well contained 192 live cells at the horizon. None of 130 eligible daughters exited S by age 48 h. At 95.5 h the median cell in S had 3,493 analog-blocked forks and fewer than 0.001 shortage-blocked forks. Replenishing substrates alone cannot remove incorporated analog. In a separate one-base comparison, adding [drug-triphosphate hydrolysis](../examples/flat_well/profiles/components/drug-triphosphate-hydrolysis.yaml) after selecting a washout protocol changed the endpoint from 362 to 384 live cells. Hydrolysis acts throughout the run. [Purified SAMHD1 experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC6205433/) motivate that sensitivity test.
- **Execution.** In the ATP-responsive one-base profile, turning on the synthetic last-site cleavage law produced no deaths. The treated well showed BAX recruitment and return, with no recorded cytosolic cytochrome c or active caspase-3. The execution test therefore failed upstream of target cleavage.

For the open experimental questions, see the [implementation and evidence table](multigeneration-cell-cycle-plan.md#coverage-and-unresolved-dependencies).

## Follow-up experiments

### The licensing minimum controls both timing and capacity

The [CDC6 profile](../examples/flat_well/profiles/components/cdc6-licensing.yaml) uses a reduced model of [CDK-dependent protection from APC/C-mediated loss](https://pubmed.ncbi.nlm.nih.gov/16153703/). The model charges translation to the existing budget. In ARC job 11804732, the vehicle median G1 among entrants moved from 640 to 716 minutes. The middle half spanned 701 to 730 minutes. A 720-minute cutoff falls inside that narrow cluster. The fraction initiating by 12 h therefore moves substantially even though the model still lacks a broad distribution. Of 240 selected daughters, 144 initiated by 12 h and 239 divided by 48 h. All 240 were HDHB positive on the first valid frame.

A separate analysis starts with the **same six G2/M founders** on the frozen plate. Both first-generation daughters count for each founder. Their maternal cells had already passed G1. These 12 daughters are a different cohort from the post-dose analysis. The volume and number of cells sharing the well can diverge after the intervention.

| Arm | Median age at native S (min) | Median loaded origin equivalents at first frame after firing | Native S exits by the end |
| --- | ---: | ---: | ---: |
| CDC6 and the synthetic 25,000 minimum | 851 | 25,021 | 12/12 |
| Same CDC6 with only a physical one-site requirement | 20.5 | 261 | 0/12 |
| One-site requirement plus a licensing effect on cyclin E–CDK2 activation | 22.5 | 302 | 0/12 |

Jobs 11804746 and 11804748 removed the minimum **after** plating. [The initiation hazard](../src/simulation/cell/replication/forks/progress.h) already depends on the number of licensed sites and kinase activity. G1 loading stops on entry. With 261 sites, two forks per origin and 1,200 bp/min, even uninterrupted synthesis by every fork for 48 h would copy only 1.80 billion of the six billion template bp. This explains how earlier entry can prevent completion in this profile. [Human fibroblast experiments](https://pubmed.ncbi.nlm.nih.gov/19440053/) motivate the [optional activation control](../examples/flat_well/profiles/components/licensing-cdk2.yaml). The paper reports p53 dependence. It does not establish the response in the AU565 reporter derivative. Measure chromatin-bound MCM, active CDK2 and first incorporation together before assigning an entry law.

### Separate recruitment, insertion and capture of BAX

Jobs 11804732 and 11804737 used the four-base feedback profile and the same cleavage rule. The [insertion experiment](../examples/flat_well/profiles/components/bax-insertion.yaml) allows recruited monomers to return to the cytosol or enter an inserted pool. Only inserted monomers feed dimers. The [capture experiment](../examples/flat_well/profiles/components/bax-capture.yaml) also allows the existing finite BCL-2 pool to bind inserted BAX. Both are reduced hypotheses motivated by [membrane insertion experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC4231651/) and [BCL-2 sequestration of inserted BAX](https://pmc.ncbi.nlm.nih.gov/articles/PMC1478188/). No effective affinity or residence time was measured in AU565.

| 10 nM arm | Deaths among selected daughters by age 48 h | Selected deaths by movie end | Other deaths by movie end | Final live count |
| --- | ---: | ---: | ---: | ---: |
| Execution with reversible recruitment | 18/100 | 18 | 15 | 144 |
| Add insertion with negligible extraction | 84/84 | 84 | 85 | 0 |
| Also allow BCL-2 capture | 8/90 | 88 | 82 | 2 |
| Add CDC6 licensing and G2 clearance to capture | 0/40 | 16 | 101 | 40 |

Every corresponding vehicle had zero deaths. Reversible recruitment alone already produced deaths with four-base feedback. Insertion is sufficient to increase death in this model and is unnecessary for the first commitment. Capture delayed many deaths past the age cutoff. All 117 deaths in the combined treated run had a recorded commitment. Its 101 other deaths comprised 83 generation-one and 18 generation-two lifetimes. Counts through the end of imaging include later events among the same selected daughters.

All 40 selected daughters in the combined treated arm were alive in native S at age 48 h. The released [lineage comparison](au565-daughter-state-audit.md#what-we-compared) reports 285/356 alive in the broader S/G2 bin and 23/356 divisions. The model still misses the mixture of trajectories. Pair a replication marker with HDHB and track BAX localization, BCL-2 binding and caspase activation in the same families to distinguish late execution from failed fork recovery.

### Growth signal restoration

In ARC job 11804744, removing the mitogen field at dosing left the original profile able to finish S under sustained withdrawal. All 90 vehicle cells in G1 immediately before the 48 h refresh divided with or without restoration. That result prompted a review of both kinase routes. The original inhibitor p27 bound cyclin E–CDK2 and left cyclin A–CDK2 free. The [p27–cyclin A–CDK2 structure](https://pubmed.ncbi.nlm.nih.gov/8684460/) supports a second binding reaction. The [optional p27 component](../examples/flat_well/profiles/components/p27-cyclin-a.yaml) uses the same finite p27 pool, preserves all three identities during binding, releases the inhibitor on dissociation and returns p27 and CDK2 on cyclin turnover. Its kinetic coefficients are synthetic.

Job 11804749 repeated the intervention with both targets. The cells received the same medium exchange at exposure hour 48. Only the mitogen concentration differed after that point. The paired analysis requires identical recorded pre-exchange cell readouts, active lifetime keys and ancestry. A cell must be in native G1 in the pre-exchange image. These are separate within-profile comparisons. Adding the mechanism changes which lifetimes reach the image.

| Medium after refresh | Native synthesis onset | Native S exit | Division by movie end |
| --- | ---: | ---: | ---: |
| Vehicle, mitogen withheld | 18/18 | 0/18 | 0/18 |
| Vehicle, mitogen restored | 18/18 | 18/18 | 18/18 |
| 10 nM, mitogen withheld | 18/18 | 0/18 | 0/18 |
| 10 nM, mitogen restored | 18/18 | 0/18 | 0/18 |

Eight hours after refresh, median free p27 in the matched vehicle cells was 100.1 nM without restoration and 8.15 nM with restoration. Median active cyclin A–CDK2 was 0.77 versus 11.29 nM. Median active forks rose from 7 to 1,099. In the drug arm with restoration, kinase activity also rose but the median active fork count was only 2.8. Growth-signal withdrawal still permits a first origin to fire. The experiment demonstrates a dependence of sustained replication on the growth signal in this profile. It does not establish reversible quiescence in AU565.

The normalization of the HDHB readout remains independent of the native events. For the age-specific optical count, the summary uses the last valid image within one imaging interval up to the cutoff, restricted to lifetimes still alive and undivided. The combined treated arm had 40/40 calls in the S/G2 bin by this definition. The fixed kinetic assumptions, common medium and equal starting molecular profiles can each suppress variation. A simultaneous measurement of loaded MCM, p27, CDK2 activity and replication in both daughters would distinguish delayed licensing from a kinase-limited post-entry stall.
