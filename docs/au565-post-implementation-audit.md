# AU565 gemcitabine after protein synthesis

**Implementation update.** The findings below describe the original
four-cell example. Steps 1–4 now have a [separate generation study](protein-study.md#follow-daughters-through-replication),
a [Gross renewal option](gross-inputs.md#use-the-protein-renewal-profile),
shared costs for the remaining regulatory proteins and
[sampled daughter outcomes](sampled-observations.md). For step 5 and
the subsequent comparisons see the [mechanism audit](au565-mechanism-validation.md).

**Can a researcher tell whether new protein production changes when a
daughter starts and finishes copying DNA under treatment?** The engine
can couple synthesis to replication. The four-cell demonstration cannot
establish that effect across generations. It runs out of both material
and time by construction. Start by fixing that experiment and its
readouts. A larger GPU run with the same inputs would hit the same limits.

This follows the [original audit](au565-gemcitabine-audit.md) and
[protein plan](protein-synthesis-plan.md). It covers the working tree
based on `6e8da53`. All calculations below use synthetic model inputs.
No parameters were fitted or simulated outcomes compared with measurements.

## Why the short well cannot prove renewal

The [short protocol](../examples/flat_well/study.yaml#L17-L29) ends at
240 min. Its [four rows](../examples/flat_well/study_cells.csv) start
in G1, S, S and M. The M cell has already spent 35 of 45 min in mitosis.
It can divide around the first exchange without copying any new DNA.
Two independent bounds rule out a new division from the other three cells.

| Check | Most favorable calculation for a cell already 10% through S |
| --- | --- |
| Remaining material | The [configured template](../examples/flat_well/profiles/epithelial.yaml#L81-L101) requires `6e9 × 0.41 / 602214076 = 4.085` fmol of modeled nucleotide per round. [Native target calculation](../src/config/cell/chemistry/network.cpp#L215-L223) and [conversion constant](../src/simulation/cell/chemistry/profile.h#L11). At least **3.676 fmol** remain. Previously incorporated material cannot be spent again. |
| Entire vehicle supply | [CDP starts at 0.1 fmol per cell](../examples/flat_well/profiles/components/renewal.yaml#L25). The CSV supplies 0.32 fmol free dCTP across the four cells. Three complete replacements each add `100 nM × 10⁻⁶ mL × 1000 = 0.1 fmol` of one-for-one precursor. Total **1.02 fmol** even before discards, finite uptake and competition. Counting every delivered gemcitabine molecule as incorporated adds at most 0.20 fmol in the exposure arm. |
| Earliest division | At most two forks per origin, 50,000 origins and 1,200 bp per fork per min give `5.4e9 / (2 × 50000 × 1200) = 45` min remaining in S. Add fixed G2 and M of 180 and 45 min. **270 min** is the earliest possible division even with instantaneous firing and unlimited supply. See [elongation](../src/simulation/cell/replication/forks/progress.h#L92-L125), [phase order](../src/cell_model/standard_models.cpp#L176-L188) and [durations](../examples/flat_well/profiles/epithelial.yaml#L25-L30). |

These bounds apply to the small renewal example. The default Gross
profile starts with 80 fmol CDP per cell and uses a different clock.

The saved A100 run (job 11802642, local `build/protein-plan/renewal-results.csv`)
contains 32 wells across two compounds, two exposures and eight combinations
of the [three supply switches](protein-study.md#isolate-the-supply-routes).
Every row reached generation 1. All three recorded production or conversion
amounts were positive exactly when enabled. The largest absolute inventory
residual divided by the larger of 1 fmol and initial plus added supply was
2.15 × 10⁻⁵. These totals support the switch and accounting checks.

With renewal enabled, the final summed CDK2 synthesis extent was
3.879–3.881 × 10⁻⁸ fmol, about **0.0032%** of the four cells' starting
0.0012 fmol. That is cumulative synthesis, distinct from net abundance
after turnover. The switch also changes CDC7 and RNR. The saved summary
cannot attribute any timing change to a single protein. Recreate the cases
with [the matrix runner](protein-study.md#run-the-pair) and retain the
per-cell events and ledgers for the next check.

## Experiment and scope

[Gross et al., cell culture and single-drug methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
used AU565 reporter cells cultured in DMEM with 10% FBS, plating 25,000
cells per well in Falcon 353047 24-well plates. After 24 h the medium
changed to FluoroBrite with serum, glutamine and antibiotics. Drug and
medium were refreshed 48 h into exposure, including a medium change for
controls. The [released doses](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1/concentrations.csv)
are 0, 0.25, 1, 2.5, 5, 10, 30 and 100 nM gemcitabine.

The [imaging and tracking methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
describe three biological replicates and four locations per well, sampled
immediately after dosing and every 30 min for 96 h. Nuclear counts and the
GFP nucleus-to-five-pixel-ring ratio give population and phase estimates.
High ratios indicate G1 and low ratios group S with G2. Tracked families
provide transitions, division and death, with border and abnormal-nucleus
exclusions. Each of the six [released phase and population tables](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1)
has 190 rows, omitting 48, 48.5 and 96 h on the inclusive grid. Preserve
those gaps. The methods describe a first-three-image baseline and a
separate time-matched control normalization. The released population series
start at one. Confirm the processing used for this specific series before
choosing its baseline.

The Gross adapter assumes a square of area 1.9 × 10⁸ µm², a 28 × 28 mesh, one
mixed depth layer, 0.8 or 1.0 mL and complete replacements at minutes
1440 and 4320. Fill, residual fraction, surface concentrations, attached
cell states, optical calibration, field coordinates and AU565 kinetic
parameters remain uncertain. Plating alone gives no evidence of quiescence.
Resolving all 48 default cases produced 16 distinct native YAML inputs,
each repeated across three replicate labels. All omitted protein synthesis
and selected observation-only apoptosis.

## Control trace

Python and study YAML meet at [WellStudy.resolve](../python/physicell/study.py#L309-L383).
The resolved native YAML passes through [cell parsing](../src/config/cell/chemistry/network.cpp#L231-L307)
and [reaction packing](../src/engine/setup/chemistry/reactions.cpp#L457-L488).
The [chemistry substep](../src/simulation/population/phenotype/chemistry/advance.cpp#L107-L151)
reads opening pools for kinase activity, commits chemical amounts, then
advances replication with the available nucleotide. [Snapshot columns](../src/output/snapshot.cpp#L286-L330)
and [well ledgers](../python/physicell/well_material.py#L267-L359) expose
cell amounts, reaction extents and field balances.

| Intervention | Path to the observable | Assessment |
| --- | --- | --- |
| Plating distribution versus dose | [Replicate CSVs and seeds](gross-inputs.md) supply phase, age, amounts and progress through [cell seeding](../src/simulation/population/lifecycle/seeding/chemical_seed.h#L18-L32). Compare stable IDs at plating and dosing. | Supported. Default generated cells start in phase 0. Replicate labels alone supply no variation. Field replacement has no cell attachment or wash-off transition. |
| Pre-dose medium, dose and refresh versus zero drug | [Gross recipes](../examples/flat_well/gross_study.py#L113-L140) resolve nM by field. [Replacement](../src/simulation/field/diffusion/advance.cpp#L97-L116) precedes [shared transport](../src/simulation/population/transport/membrane/exchange.cpp#L93-L114). Read retained, added, discarded and intracellular fmol in `exchanges.csv` and `bath.csv`. | Supported with complete recipes. Default Gross uses only drug and a constant synthetic mitogen. The short example starts its added nutrients at zero and washes drug out at minute 120. |
| Block entry versus activation, then RNR binding versus DNA incorporation | [Drug profile](../examples/flat_well/profiles/gemcitabine.yaml#L19-L51) uses membrane exchange and ATP-dependent activation. [Paired controls](../examples/flat_well/study_controls.py#L41-L65) isolate parent drug, dFdCDP, RNR adduct, dFdCTP, DNA analog and stalls. | Reduced kinetics. The [pathway review](https://pmc.ncbi.nlm.nih.gov/articles/PMC4189987/) supports distinguishing both target routes. The well readouts alone cannot identify their rates. |
| Fuel versus amino acids versus translation capacity | [Cell program](../examples/flat_well/profiles/components/renewal.yaml) now specifies twelve targets. [Allocation](../src/simulation/cell/chemistry/allocation.h#L128-L160) reserves maintenance and capacity before sharing finite reactants. [Phenotype](../src/simulation/population/phenotype/phenotype.h#L82-L101) applies pending solid volume. Read ATP, residues, turnover and size. | Implemented for named targets. The updated profile replaces [external sources](../examples/flat_well/profiles/epithelial.yaml#L134-L219) for cyclin D–CDK production, EMI1, p21 and BH3. Cyclin A assembly now consumes both partners. |
| Kinase replenishment versus a later firing route | [Fork state](../src/simulation/cell/replication/forks/progress.h#L51-L83) uses CDC7-dependent phosphorylation for the early route. The late kinase contributes independently. [Cycle control](../src/simulation/population/phenotype/cycle/control.h#L25-L45) consumes firing and replication completion. Inspect firing, S entry, incorporation and exit separately. | [Isolated maturation test](../tests/python/integration/test_protein_synthesis_run.py#L289-L314) verifies a generic kinase. Dynamic loading of replication origins is absent. The combined example starts with mature CDC7 and both routes. |
| Observe cleavage versus execute death | [Gross override](../examples/flat_well/gross_study.py#L170-L189) enables a synthetic last-site model. [Commitment](../src/simulation/cell/fate/apoptosis/intrinsic.h#L18-L34) is consumed once by [phenotype](../src/simulation/population/phenotype/cycle/control.h#L49-L50). See [restart and death checks](../tests/python/integration/test_intracellular_chemistry_run.py#L573-L608). | Both default examples use `observe` with zero baseline death rates. Cleavage alone cannot lower the live count. The execution rule remains a hypothesis for this line. |
| Field exit versus later S entry or death | [Sampling](../python/physicell/well_observations.py#L128-L201) supports weighted fields, explicit denominators and supplied optical channels. [ObservedCohort](../python/physicell/lineage.py#L119-L183) records visibility. | Partial. Gross defaults to whole-well phase and groups M with S/G2. No optical signal is generated by that profile. [Daughter scoring](../examples/flat_well/score_gross.py#L63-L99) now follows observed events in sampled mode. |

## Follow-up plan

### 1. Prove a daughter can complete a cycle

Keep the current short control for depletion. Add a separate synthetic
vehicle case in [protein_study.py](../examples/flat_well/protein_study.py#L95-L116)
starting in G1. Calculate material and time bounds before launching it.
For example, one founder and both daughters need at least 12.255 fmol
of available cytidine equivalents for three completed rounds. Supply a
finite excess and check actual uptake and conversion. Keep a matched
depleted case. Avoid using a seeded M cell as proof.

- Require a founder and a daughter to pass firing, first incorporation,
  S exit and division in order. Retain incomplete tracks. Start CDC7
  and phosphorylation at zero with late firing off. Compare synthesis on,
  synthesis off and maturation blocked. Restore the late route separately.
- Run the eight renewal combinations with identical seeds and report
  the limiting inventory per arm. Verify free plus bound protein, DNA,
  ATP plus ADP, recovered and lost residues, field deliveries, disposal and
  removals. [Resident chemistry](../src/simulation/population/storage/chemistry/resident.h#L185-L279)
  partitions amounts and extents, copies maintenance history and moves
  surviving rows. Check stable IDs, relocation, death, slot reuse and
  restart across an actual daughter transition. Refine chemistry, transport
  and phenotype clocks independently as required by [P4](protein-synthesis-plan.md#p4-verify-replenishment-across-generations).

### 2. Make the study and protein inputs composable

The original [short example](../examples/flat_well/protein_study.py#L62-L79)
bundled resolved drug settings into its cell. Substituting that cell
alone into Gross with all recipes supplied reproduced a conflict at
`metabolism/membrane/drug/kin`. Using the complete profile set and four
inventory mappings instead produced valid native YAML for R1-T1 and
R1-T8 at 0.8 mL. This diagnostic substitution loses the separate Gross
parameter records. It only establishes that the engine accepts the layout.

Move the optional program into a cell profile before [profile resolution](../python/physicell/study_profiles.py#L198).
Let compounds own transport and drug reactions. Preserve unknown inputs
and require explicit pre-dose, dose and refresh recipes in nM. Retain
the original Gross defaults when omitted. Verify identical resolved Python
and study YAML, direct native validation, matched controls, both compounds
and unchanged cellular stores at exchange. Include precursor and residue
inventories alongside drug. No extra resident state is needed.

Fix two input discrepancies at the same boundary.

- Python serialized and reloaded an external first-order sink of free
  CDK2 at 0.2/min. [Native validation](../src/engine/setup/chemistry/reactions.cpp#L319-L329)
  rejected the undeclared loss. Apply the same net identity checks in
  [Python](../python/physicell/protein.py#L542-L577). Reject that case
  and accept balanced transfers and declared selective turnover in both.
- [Study units](../python/physicell/study_profiles.py#L155-L156) label
  `energy_per_protein` as fmol ATP per protein. The native coefficient
  is fmol ATP per fmol protein. Clarify the ratio, explicitly migrate
  ambiguous metadata and preserve native numbers. A synthetic 2 fmol
  extent at cost 4 must debit 8 fmol ATP and return 8 fmol ADP.

### 3. Isolate the resource that changes behavior

At 2,000 µm³ the example's [membrane equation](../src/simulation/cell/metabolism/oxidation.h#L92-L105)
gives gross residue influx of `0.2 × 2000^(2/3) × 0.002 / 1000`, about
0.0000635 fmol/min at the fresh concentration. Bulk demand alone is
15 fmol residues/min. Turnover also supplies residues. Measure which
constraint binds before interpreting an inhibitor.

Use the [existing controls](../examples/flat_well/protein_study.py#L128-L159).
For a synthetic one-minute check with ample ATP, 15 fmol requested and
1 fmol available, both 20 and 6.67 fmol/min capacity yield 1 fmol.
With 20 fmol available they yield 15 and 6.67. Compare a CDC7-only block
at ample supply. Trace maturation, phosphorylation and firing. Repeat
fuel withdrawal and refeeding with maintenance history on and off.

For a question involving translation of p21 or other remaining sources,
put the named target under the existing budget with explicit rate, length,
ATP cost, turnover and partner identities. Remove the corresponding
external source, preserve regulation and verify zero new product during
starvation. Binding must transfer existing material once. Test cleavage,
execution and blocked pore formation with and without drug. Keep effective
external sources explicit where their production is outside the question.

### 4. Carry sampled observations into daughter outcomes

Replaying the [cohort test](../tests/python/api/test_sampled_observations.py#L76-L104)
gave a daughter leaving at minute 2. [Whole-well follow-up](../python/physicell/lineage.py#L337-L356)
counted her true S entry at minute 3. With the sampled mode selected,
the Gross scorer included her in S/G2 in this synthetic replay. Preserve
the whole-well diagnostic separately. For sampled
scoring, let the observed track own valid reporter calls and transition
intervals by field, stable ID and generation. Censor at exit, exclusions
or last usable frame. Require this daughter to remain censored. Test
missing images, invalid ratios and continuing mother IDs after division.

Originally a post-exchange sample supplied derived bath values only and
omitted the pooled row. Preserve an explicit unavailable pooled row. Allow a
labeled carry-forward of cell counts only for instantaneous field-only
replacement with unchanged cells. Keep the exchange receipt separate.
Support an explicit first-N-image baseline if confirmed for the target
series. Test asymmetric field sizes, zero baselines and replay across
restart. These changes belong in observation and scoring code and must
leave the simulation and material balances unchanged.

### 5. Decide whether to model origin loading

This section records the original proposal. The implemented version
derives available sites from conserved helicase pools. See
[replication forks](settings-reference.md#replication-forks).

The genuine engine gap is distinguishing **fewer prepared origins** from
**slower activation of prepared origins** at fixed kinase activity. The
current model resets [fork state at division](../src/simulation/cell/replication/forks/progress.h#L161-L169)
and uses a fixed count. [Matson et al.](https://doi.org/10.1083/jcb.201902143)
distinguish MCM loading and checkpoint behavior in a different system.
Gross phase fractions cannot establish that cause in AU565.

If this becomes the question, add an optional per-cell count of loaded
sites owned by the fork state. Specify eligible sites, loading rate in
sites/min, regulators and any molecular cost in fmol/site. Limit loading
to G1 and available material. Both routes may fire only loaded sites.
Keep a checkpoint response independently switchable. Seed explicitly,
reset loading for each daughter's next cycle, preserve unresolved DNA,
relocate and checkpoint the count, and expose loaded and fired sites.
Omission must preserve fixed-origin results. Test loading off versus
kinase off, checkpoint off, and restoration during G1 in Python and YAML.
Chromatin-bound MCM, kinase activity and a DNA synthesis pulse could
separate these hypotheses. No new post-division timer is justified here.

## Original audit scope

This pass checked the released clocks, resolved inputs, saved run summary
and independent bounds. All 31 targeted Python tests passed across protein
configuration, ledgers, sampling, study assembly, plating and source
loading. The existing FP32 SYCL CLI validated the two composed inputs and
rejected the extra sink. No new simulation ran. The combined multigeneration
test, assay-specific reporter and biological validation remain open.
