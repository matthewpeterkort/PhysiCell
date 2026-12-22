# Reproduce the flat-well damage controls

Use [damage-response.yaml](../examples/flat_well/damage-response.yaml) for the seven extensions to the [stress-response plan](flat-well-stress-response-plan.md). The inputs exercise hypothetical epithelial cell behavior. The [comparison](variation-results.md#damage-response) reports the measured gaps in the AU565 example.

## Run paired wells

Set `CLI` to the absolute path of the built executable. Set `SOURCE` to the folder with the authors’ [concentration table](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1). Use a fresh output path per invocation. The runner reads concentrations during preparation and keeps the population measurements out of the model.

```bash
export PYTHONPATH="$PWD/python:$PWD/examples/flat_well"
base=examples/flat_well
run_pair() {
    python "$base/variation.py" "$SOURCE" "$base/variation_plate.csv" "$1" \
        --config "$base/damage-response.yaml" --challenge response \
        --arm lognormal-empirical --executable "$CLI" --backend cuda "${@:2}"
}
run_pair results/empty --seed 17
run_pair results/reserve --reserve-min 30 --seed 17 --seed 29 --seed 41
run_pair results/no-activation --reserve-min 30 --seed 17 --control no_activation
run_pair results/no-feedback --reserve-min 30 --seed 17 --control no_activation_feedback
run_pair results/turnover --reserve-min 30 --seed 17 --control cytidine_turnover
```

The frozen 64-cell plate retains position, replication fraction and phase. The synthetic `--reserve-min` adds free nucleotides only to S founders. For each base, multiply its stoichiometry in nucleotides per bp by the smaller of remaining template length and the opening fork demand. Divide by 602,214,076 molecules per fmol. The opening demand is twice the fired origin count times fork speed times minutes. This is a sensitivity test. A measured free pool belongs in the input plate instead. Omit the switch to keep existing amounts.

The [Python runner](../examples/flat_well/variation.py) exposes the same choice through `comparison(..., reserve_min=30, control="no_activation_feedback")`. A control can add or omit profiles, replace a declared path, or change a named condition measurement in its original units. Run `study.resolve()` to inspect the per-well model. Every well saves its resolved `model.yaml`. Preserve the generated founder CSV and study manifest with it.

## Change one mechanism

The examples below are synthetic. The [component files](../examples/flat_well/profiles/components) specify the evidence and numerical assumptions. Use these objects with `MembraneExchange.carrier`, `ReplicationForks.termination`, `ReplicationForks.cleavage` and `IntracellularChemistry.lesion_classes`. The surrounding model supplies the named species and fields.

```python
from physicell import ForkCleavage, ForkTermination, LesionClass, LesionRepair, ReversibleCarrier

carrier = ReversibleCarrier(capacity_fmol_per_min=0.0002, half_mM=0.0001)
termination = ForkTermination(extension_nt=1, extension_per_min=4)
cleavage = ForkCleavage(nuclease="active_MUS81", rate_per_mM_min=2, turnover_per_min=1)
joining = LesionRepair(name="joining", enzyme="active_end_joining",
                       rate_per_min=0.005, turnover_per_min=0.02)
breaks = LesionClass(lesion_class="breaks", daughter_fraction=0.5,
                     lesions_per_collapse=1, lesions_per_cleavage=1, repair_routes=(joining,))
```

| Input | Intervention | Readout and limits |
| --- | --- | --- |
| [M1. Carrier](../examples/flat_well/profiles/components/carrier-transport.yaml) | Set `capacity_fmol_per_min` to zero for permeability alone. Set both permeabilities to zero for carrier alone. | The reversible carrier uses the difference of outside and inside concentrations divided by their sum plus `half_mM × (1 + competitor / competitor_half_mM)`. Multiply by capacity for net inward fmol per minute. The external competitor occupies the carrier. It needs a separate route for its own transport. Use mM fields and center-voxel transport-only exchange. See `bath.csv` for net clearance, removed cells and medium exchanges. |
| [M2. Feedback](../examples/flat_well/profiles/components/dctp-feedback.yaml) | Remove only the first phosphorylation inhibitor. Cross with `no_hydrolysis` and `no_feedback_or_hydrolysis`. | Compare `chemical_rate_epithelial.first_phosphate`, phosphate pools, RNR adduct and DNA analog. The simple inhibition factor is 1 divided by (1 + free dCTP in mM / inhibition scale). The scale is synthetic. |
| [M3. Termination](../examples/flat_well/profiles/components/masked-termination.yaml) | Compare `immediate` with one paid extension nucleotide. Omit the block for the original effective law. | `fork_pending_extension`, `fork_terminal_repairs`, `fork_masked_total` distinguish terminal excision and masking. The composition-averaged extension hides the analog from terminal excision. Sequence and excision of overlying bases remain unresolved. |
| [M4. Breaks](../examples/flat_well/profiles/components/fork-breaks.yaml) | Compare `no_cleavage`, `no_collapse` and `no_break_signal`. | `fork_cleaved` is a subset of `collapsed_forks`. Only the remaining collapses receive the generic yield. Track `inherited_bp` and `gap_filled_bp` separately from new replication. |
| [M5. Signaling](../examples/flat_well/profiles/components/checkpoint-sensors.yaml) | Disable stall sensing with `no_atr` or break sensing with `no_atm`. | Compare activated kinases, p53, p21, BH3, pores, caspases and native death. Stalled fronts stand in for exposed single strands. The reporter line's p53 response remains uncertain. |
| [M6. Repair](../examples/flat_well/profiles/components/fork-breaks.yaml) | Set either repair rate to zero or select `no_break_repair`. | Compare `dna_formed_epithelial.breaks`, `dna_repaired_epithelial.breaks`, remaining lesions and per-route counts. A repaired lesion cannot pay for DNA synthesis. Seed with `dna_lesions.breaks` in the plate. Use `source: lesion`, a class name and `units: lesions` in a regulator. Keep legacy single-pool `dna_damage` separate. |

Rebuild checkpoints for response-enabled runs from the original inputs after the format change. Older checkpoint data lacks the new pending-front state. Restart comparisons require the same model, plate, precision and executable.

## M7. Test persistent withdrawal

```bash
for time in 240 1680; do
    for arm in p16 chromatin oxidative combined; do
        python "$base/rechallenge.py" "results/$arm-$time" --arm "$arm" --time "$time" \
            --backend cuda --executable "$CLI"
    done
done
python "$base/rechallenge.py" results/isolated --arm combined --time 1680 --isolate \
    --backend cuda --executable "$CLI"
```

[Rechallenge settings](../examples/flat_well/rechallenge.yaml) restore mitogen at minute 240. The interruption happens at restoration or 24 hours later. The two wells receive matched exchanges. With `--isolate`, both oxidative or combined wells suppress inducible BH3 from plating. Keep the intact control. Inspect `lifetimes.csv` for deaths before restoration, which are ineligible for the challenge. A cohort with no live cells at restoration has no withdrawal rows.

For viable cells, `withdrawal.csv` records phase at challenge, first sampled energy shortfall, first S entry, outcome and viable descendant depth. The seven-day follow-up checks ATP every 30 minutes. A transient deficit between samples can be missed. Productive division requires at least two descendant generations on a viable branch. Continued G1 withdrawal under this challenge is insufficient to diagnose senescence.


## Replay the retrospective plate 1 fit

The [Gross study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) used AU565 cells with an HDHB reporter. This comparison covers the gemcitabine series on a scaled plate. Keep the fitted control separate from the unfit challenge. The estimates depend on this cell model, segmentation proxy and dosing protocol.

```bash
run_pair results/fit --reserve-min 30 --control gross_plate1_fit \
    --seed 17 --seed 29 --seed 41
run_pair results/eight --reserve-min 30 --control gross_plate1_fit --seed 17 \
    --well R1-T1 --well R1-T2 --well R1-T3 --well R1-T4 \
    --well R1-T5 --well R1-T6 --well R1-T7 --well R1-T8
```

Pass `control="gross_plate1_fit"`, `reserve_min=30` and `wells=["R1-T6"]` to the Python comparison to include 10 nM and its matching vehicle. Each first daughter inherits its mother's ID or receives a new ID. Join on ID and generation, then stop at the first division, death or 48 hours. The cohort includes immediate daughters of cells alive at dosing born by exposure hour 47.

The starting profile is `selective_dck`. It retains the four-base resource budget and both checkpoint sensors. It adds CDC6 licensing, finite loading, G2 E2F turnover, p27 binding to cyclin A, correlated licensing protein production, S-restricted cyclin A supply and loading-dependent cyclin E activity. These choices are synthetic. The [dCK profile](../examples/flat_well/profiles/components/dck-turnover.yaml) uses the [wild-type kinetic measurements in Table 1](https://pure.mpg.de/rest/items/item_599166/component/file_599165/content#page=5). It replaces the mass-action reaction, removes the duplicated enzyme regulator and keeps the ATP charge. The synthetic [HDHB profile](../examples/flat_well/profiles/components/hdhb-selectivity.yaml) tests weaker cyclin E export based on [Spencer et al., Figure 1E](https://pmc.ncbi.nlm.nih.gov/articles/PMC4001917/).

Fit the two quantities separately using seed 17 and plate 1. Average absolute error over paired, nonmissing half-hour measurements. For the reporter use vehicle only. Reclassify the frozen nuclear-to-ring ratios over cutoffs from 0.001 through 2 in steps of 0.001. The best cutoff was 0.749. For feedback, compare the 10 nM relative live count at 10, 25, 60, 150 and 400 µM inhibition scales. The best value was 400 µM, at the search boundary. The [purified enzyme study](https://pubmed.ncbi.nlm.nih.gov/8494545/) supports inhibition but does not supply this fitted value. Do not treat it as an AU565 binding constant.

For plates 2 and 3 use the mean of seeds 29 and 41. These plates were excluded from the two-parameter search. Earlier investigation used pooled outcomes, so this comparison is retrospective. The extra doses use seed 17 only. See [the results](variation-results.md#retrospective-fit).


## Test the timing of death

The [timing audit](variation-results.md#timing-of-death) uses the same cells, dose schedule, kinase reporter and four-site execution rule as the plate 1 comparison. Use the `run_pair` function above. The extra profiles are optional, and the model records their hashes.

```bash
components=examples/flat_well/profiles/components
run_pair results/timing --reserve-min 30 --control gross_plate1_fit \
    --seed 17 --seed 29 --seed 41 --well R1-T6 --well R1-T7 \
    --add-profile "$components/procaspase-renewal.yaml" \
    --add-profile "$components/partial-protein-supply.yaml" \
    --add-profile "$components/procaspase3-renewal.yaml" \
    --add-profile "$components/gross-cleavage-fit.yaml" \
    --readout chemical_pool_pro9 --readout chemical_pool_pro3 \
    --readout chemical_pool_HDHB_nuclear --readout chemical_pool_HDHB_cytoplasmic
```

In Python, pass the same file paths as `add_profiles` and native column names as `readouts` to `comparison`. The CLI automatically includes matched vehicle. The study saves a `death_intervals.csv` next to each well's `lifetimes.csv`. It counts each native death once across all generations. An event exactly at an exchange belongs to the interval ending there. Times are minutes from plating unless the column says `since_dosing`. The total must equal the final cumulative death count. Keep the age-selected daughters separate from the whole population.

The following interventions test different explanations. Each starts at plating and can change which mothers produce daughters.

| Question | Extra profiles after the fitted control |
| --- | --- |
| Does a finite initiator pool limit execution? | `procaspase-renewal.yaml` adds budgeted procaspase-9 production. Omitting it preserves the original pool. |
| Does replenishment move depletion downstream? | Add `procaspase3-renewal.yaml` to supply the effector precursor. Both controls assume one initial inventory per day at reference size. The inventory tags use the corresponding protein name across all its forms. |
| Can p21 explain the fluorescence reversal? | `p21-source-off.yaml` suppresses new p21. Compare with `p53-activity.yaml` followed by `p53-transactivation-off.yaml`, which also suppresses p53-driven BH3. |
| Does selective p21 degradation produce the same effect? | `pcna-p21.yaml` models binding to finite sites in S, release and Cdt2-dependent turnover. Measure `chemical_pool_PCNA_p21` and `chemical_rate_epithelial.Cdt2_degrades_p21`. Phase eligibility approximates DNA loading. |

The fitted timing experiment uses the slower procaspase-9 source and partial p21 source in `partial-protein-supply.yaml`. It leaves the procaspase-3 source at the full reference value. The example's cleavage rate is specific to its hypothetical substrate. It must not be interpreted as a measured caspase kinetic constant.

