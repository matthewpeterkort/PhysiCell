# AU565 gemcitabine mechanism audit

**Historical results.** These measurements predate the correction to
finite fork turnover. The [daughter-state audit](au565-daughter-state-audit.md)
repeats all eight doses and traces the remaining discrepancies. The old
numbers below document the failure and must not be used as the current
model's predictions.

**The reduced simulation does not reproduce the study.** It captures growth
in vehicle and net loss at high doses. It misses the untreated phase mix,
the progressive slowdown at intermediate doses and the timing of loss.
No rates were fitted. The first discrepancy to investigate is already
present before drug delivery.

## Protocol and comparison

[Gross et al., Figures 1–3 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
plated 25,000 AU565 reporter cells per 24-well plate well. After 24 h the
researchers switched to FluoroBrite with 10% serum, glutamine and antibiotics,
then added drug. They replaced medium and drug after 48 h of exposure,
including the control exchange. They imaged four locations every 30 min
for 96 h with three biological replicates. The reporter separates G1
and S/G2 using nuclear and surrounding GFP signals. Counts alone cannot
identify the underlying reaction rates.

The [first-round data](https://github.com/meyer-lab/DrugResponseModel.jl/tree/377638d2adde53065f995255a8636bd17b1a6cf4/data/AU565_round1)
supply the assignments. This comparison covers **one cell line and one
single-agent series**. The [tile runner](../examples/flat_well/gross_tile.py)
uses the same 64 founders and random seed 17 in eight separate wells.
It scales area and assumed 0.8 mL fill by 64/25000, giving 486400 µm²
and 0.002048 mL in one mixed voxel. The scaled lateral resolution is
`round(28 × sqrt(64/25000)) = 1` along each axis. The per-well manifests
and native logs confirm that every cell sees the same extracellular
concentrations at a given time. The diameter, actual
fill, attachment history, concentrations at the cell surface and imaging
locations were not measured for this model. The [medium](../examples/flat_well/profiles/components/renewal.yaml)
is a numerical nutrient supply, not a reconstruction of the named products.
Edge effects and population variability need separate checks at scale.

Only the CONTROL sheet of the [duration workbook](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/CCDurations.xlsx)
enters construction. Sample one of 513 complete G1 and S/G2 pairs per
founder, then draw a uniform age within that cycle. The example assumes
180 min G2 and 45 min M, linear loading during G1 and linear progress
during S. The resulting 32 G1, 26 S, five G2 and one M cells are a
hypothesis about plating. Treated phase durations and population curves
are excluded from setup. The untreated comparison is not independent
of these starting assumptions.

With a compiled CUDA CLI and the released data directory in `DATA`, the
following reproduces the reduced design. Use an empty output location.
The default study retains raw snapshots. Scratch mode here retains the
tables and events only.

```sh
PYTHONPATH=python python examples/flat_well/gross_tile.py \
  "$DATA/AU565_round1" build/au565-diagnostic --cells 64 --seed 17 \
  --well R1-T2 --well R1-T3 --well R1-T4 --well R1-T5 --well R1-T6 \
  --well R1-T7 --well R1-T8 --control-durations "$DATA/CCDurations.xlsx" \
  --apoptosis-target-sites 4 --executable ./project_gpu --backend cuda \
  --revision "$(git rev-parse HEAD)" --capacity 8192 --temporary-snapshots /tmp
```

### Results across all eight doses

ARC job 11802935 used a working tree based on `6e8da53`, CUDA FP32 and
one A100. The study ran from plating through 96 h after dosing. At
dosing, 95 cells were alive in every well. The model put 74.7% in S/G2/M.
The untreated reporter mean was 38.2% S/G2. The simulation uses whole-well
live phases and a pre-exchange count at time zero. The paper starts
imaging after exchange. These observation methods differ.

Pair each `field=well` row in `predictions.csv` with the mean of nonblank
[released observations](../examples/flat_well/au565_observations.py) at
the same dose and minute. Each population is relative to its own count
at dosing. Entries show **observed / simulated** values. The mean absolute
errors use all 190 shared times per dose, through 95.5 h. The released
series omits 48, 48.5 and 96 h. No interpolation or exclusion of difficult
doses was used. The final column compares phase fractions in percentage
points, with M included on the simulated side.

| Gemcitabine nM | Population 47.5 h | Population 95.5 h | Population error | Phase error |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.913 / 1.989 | 3.368 / 3.979 | 0.422 | 21.1 |
| 0.25 | 1.865 / 1.989 | 3.369 / 3.979 | 0.421 | 21.2 |
| 1 | 1.852 / 1.989 | 3.255 / 3.853 | 0.440 | 22.5 |
| 2.5 | 1.885 / 1.989 | 3.117 / 3.768 | 0.432 | 21.4 |
| 5 | 1.713 / 1.989 | 2.510 / 3.516 | 0.572 | 20.6 |
| 10 | 1.384 / 1.800 | 1.520 / 3.474 | 0.775 | 24.3 |
| 30 | 1.155 / 0.347 | 0.480 / 0.253 | 0.366 | 30.1 |
| 100 | 0.937 / 0.516 | 0.376 / 0.053 | 0.297 | 26.6 |

At 30 nM the model lost cells too early. At 10 nM, no modeled deaths
occurred and the live count rose sharply after the refresh. The data
alone do not distinguish altered division from loss. In the vehicle,
188 simulated daughters born after dosing completed a cycle. Their G1
mean and sample standard deviation were **10.59 ± 0.17 h**. The 513
complete control workbook pairs gave **17.85 ± 7.38 h**. Mean simulated
S entry to division was 32.07 h compared with 22.40 h for workbook S/G2.
These summaries condition on completion and have different selection
and reporter rules. They diagnose an overly synchronous model and
cannot establish a molecular cause.

### Paired controls

ARC job 11802954 repeated the same plating with the [study controls](../examples/flat_well/study_controls.py).
At 4 h all treated cases had 95 live cells and 29.756 nM in the bath.
The two middle columns give the intracellular sums in fmol from
`material.csv`. Death counts are cumulative onset events through 95.5 h.
The vehicle in each pair reached 378 live cells without a death.

| 30 nM intervention | RNR adduct at 4 h | DNA analog at 4 h | Live at 95.5 h | Deaths |
| --- | ---: | ---: | ---: | ---: |
| Full numerical example | 0.29003 | 0.000293 | 24 | 144 |
| `no_incorporation` | 0.29003 | 0 | 378 | 0 |
| `no_RNR_binding` | 0 | 0.002260 | 32 | 96 |
| `no_p53_response` | 0.29003 | 0.000293 | 168 | 0 |

The last control removes both p21 and BH3 production. It is not a
TP53 genotype experiment. Removing RNR binding redirects material that
can reach the triphosphate. It does not isolate one downstream variable.
The full model closes the live ledger at 30 nM with 64 founders plus
104 divisions minus 144 deaths. Across eight wells the largest absolute
bath residual divided by the greater of 1 fmol or initial plus added
material was below 0.000006. This checks numerical bookkeeping only.

## What the simulator represents

Use the [configuration guide](gross-inputs.md#change-a-mechanism-without-editing-code)
for switches, paths, units and profile overrides. Python configuration
resolves to the same native YAML consumed by the CLI. Optional controls
below preserve the prior behavior when omitted.

| Intervention | Input, execution and observable |
| --- | --- |
| Medium changes and membrane transport | [Protocol](../examples/flat_well/profiles/components/gross.yaml) and [compound](../examples/flat_well/profiles/gemcitabine.yaml) supply exchange times, permeability and dose. [Well resolution](../python/physicell/study.py) builds the schedule. [Transport](../src/simulation/population/transport/membrane/hybrid.h) shares the bath. Inspect `exchanges.csv`, bath and intracellular parent. |
| ATP, amino acids or kinase synthesis | [Python protein model](../python/physicell/protein.py) and [native inputs](../src/config/cell/chemistry/network.cpp) feed [reaction setup](../src/engine/setup/chemistry/reactions.cpp). [Allocation](../src/simulation/cell/chemistry/allocation.h) and [translation](../src/simulation/cell/expression/translation.h) charge realized production. Read mature and immature pools and `protein_material.csv`. |
| Activation versus incorporation or RNR binding | The compound separates parent, three phosphorylated intermediates, adduct and clearance. [Reaction kinetics](../src/simulation/cell/chemistry/reaction_inputs.h) precede [fork copying](../src/simulation/cell/replication/forks/progress.h). Each committed DNA increment consumes normal nucleotide or analog. Compare the paired controls above. |
| Helicase supply versus initiation | [Python licensing](../python/physicell/chemistry.py#L198-L229), [direct YAML](../src/config/cell/chemistry/network.cpp#L129-L165) and [packing](../src/engine/setup/chemistry/network.cpp#L191-L219) require compatible internal inventories. The [substep](../src/simulation/population/phenotype/chemistry/advance.cpp#L76-L103) sees committed loading, with kinase and CHK1 modulation sampled at substep opening. Loaded MCM limits firing. Stalled forks retain capacity. Observe loaded MCM, active CHK1, fork counts and S entry. |
| Reversible BAX assembly versus death | [BAX inputs](../examples/flat_well/profiles/components/bax-traffic.yaml) use two identical partners per binding step. The [apoptosis update](../src/simulation/cell/fate/apoptosis/intrinsic.h) reads the resulting pores. `observe` stops at cleavage. Configured execution produces one commitment for [phenotype](../src/simulation/population/phenotype/phenotype.h) to consume. Compare cytochrome c, commitment and death onset. |
| Lineage and field sampling | [Chemistry storage](../src/simulation/population/storage/chemistry/resident.h) unloads helicase before daughter partition. [Observation](../python/physicell/well_observations.py) and [lineage](../python/physicell/lineage.py) distinguish division, death, disappearance and censoring. A whole-well phase fraction cannot establish optical accuracy. |

[Origin licensing experiments](https://doi.org/10.1083/jcb.201902143)
motivate separating preparation from firing. The ceiling of 12,000
simultaneous forks comes from a [different replication model](https://pmc.ncbi.nlm.nih.gov/articles/PMC4829661/).
The CHK1 feedback is a reduced hypothesis. None of these numbers
measure AU565 behavior. Loading uses existing chemical pools and costs
one ATP equivalent per loaded complex in this example. Division unloads
the complexes. Relocation and restart use the existing pool and fork
columns. A fixed site ceiling still applies.

The [BAX return measurement](https://pmc.ncbi.nlm.nih.gov/articles/PMC4291481/)
is from a different cell system. The transferred rate is 0.00468 per
second times 60, or 0.2808 per minute. The association convention borrows
from [EARM](https://earm.readthedocs.io/en/latest/_modules/earm/albeck_modules.html).
The example converts molecule-based association to 1/(mM min) using
60 s/min, 602214076 molecules/fmol, the starting cell volume in pL and
a reference mitochondrial fraction of 0.07. The monomer coefficient
includes a factor of one half. The tetramer is an effective conducting
unit. Neither whole-pore rounding nor the four-site lethal target has
been established for this assay.

Earlier diagnostic controls used different inputs. With a fixed starting
G1 phase and partial loading, renewal plus licensing without execution
gave 18.93-fold vehicle growth in job 11802891. Enabling the old
irreversible pore example killed both wells before dosing. Reversible
exchange with a single assembly reaction still lost the control after
dosing in job 11802907. Reversible pairing and assembly with a fork
ceiling in job 11802923 gave 250, four and two live cells at 96 h for
vehicle, 30 and 100 nM respectively, from 64 at dosing. Changing multiple
features between these runs prevents attributing the difference to any
one coefficient.

## Next experiments

1. **Separate inherited G1 variation from the reporter.** First replay the
   untreated [sampled observations](sampled-observations.md) with measured
   fields, ratio mapping and censoring. Compare birth to S and S to division
   separately, including unresolved daughters. Check whether measured
   helicase pools, loading and kinase activities vary across mothers and
   sisters. Start with existing plating columns and expression regulators.
   If those cannot preserve observed sister differences, extend
   [chemical partition](../src/simulation/population/storage/chemistry/resident.h)
   with an optional measured split law for selected conserved pools.
   Partition a complex once in fmol, preserve its inventory across both
   daughters, and retain the current equal split when disabled. Verify
   sister identity, relocation and restart across division. A change
   in reporter threshold must leave the live state unchanged.
2. **Test the upstream explanation for the sharp dose transition.**
   [Gemcitabine metabolism](https://pmc.ncbi.nlm.nih.gov/articles/PMC4189987/)
   includes feedback and competing routes. The numerical drug profile
   currently uses effective phosphorylation and a single clearance pool.
   Use existing enzyme, inhibitor and regulator inputs to distinguish
   dCTP feedback from deamination. Check free drug, phosphorylated
   pools, adduct, incorporation and bath recovery during washout.
   Measure these independently before choosing rates. Keep ATP and
   drug inventories balanced. Check each route with its catalyst disabled.
3. **Separate stalled replication from persistent damage.**
   [MRE11 excision](https://pmc.ncbi.nlm.nih.gov/articles/PMC7259961/) and
   [BRCA2/RAD51 effects](https://pmc.ncbi.nlm.nih.gov/articles/PMC4185294/)
   were studied in other systems. This profile does not enable collapse or
   a named lesion class. Existing stall, restart and gap filling cannot
   track removal of an incorporated analog. If pulse and washout data
   require that distinction, let the fork owner track the excisable fraction
   of incorporated analog in fmol. Debit DNA and credit an identified
   product, charge replacement nucleotide, and preserve the resulting gap
   across division, death and restart. Check equal starting DNA with and
   without repair. Disable all extra state when omitted.
4. **Separate signaling from execution.** Verify TP53 function in the
   reporter derivative before assuming the p21 and BH3 response. See
   [AU565 evidence](au565-gemcitabine.md) and [XIAP regulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC1570423/).
   Separate p21 and BH3 perturbations and measure cytosolic cytochrome c,
   free effector caspase and loss of viability. Test reversible sequestration
   with the existing reaction system before adding another death law.
   Keep cleavage-only and pore-blocked controls. Require a single death
   event and an unchanged vehicle ledger for a drug-specific effect.

For each candidate, check a pair through Python and direct YAML, then
measure time per cell-step, storage and launch count on the same input.
A mismatch in counts alone cannot select among these mechanisms. No
full-duration 25,000-cell plate or fitted AU565 profile is implied.

## Performance evidence

On an A100, a 30-step Nsight Systems trace of 25,000 cells spent 44.2%
of CUDA kernel time on membrane transport and 42.2% on intracellular
chemistry. Stopping Newton iteration at a stationary representable value
and reusing chemical workspace reduced membrane time from about 155 to
34 ms and chemistry from 148 to 135 ms in comparable traces. The chemistry
workspace now needs three values per species plus one per reaction,
with a bounded local path and a larger fallback.

For the same renewal profile, seed and 250,000-slot capacity, five
paired pre-dose windows of 90 steps reduced median native time from
1.0631 to 0.6268 s (41% lower, job 11802859). All 75,000 event identities
and types matched. Event times differed by at most 0.000000081 min and
the maximum field difference was 0.00000131 mM. Slurm marked job 11802859
failed because the separate analysis script missed an import after all
ten native timings had been recorded. The corrected replay completed in
job 11802867. Three replays reduced median analysis time from 3.8591 to
2.473 s with identical tables.

Job 11802955 checked the new YAML on 25,000 cells. The median of three
90-step windows was 0.6042 s for renewal alone and 0.4071 s with licensing
and BAX enabled. These profiles visit different states. The difference
does not measure the cost of adding the mechanisms to a replicating cell.
Each of the following jobs ran wells sequentially on one A100. Each well
started with 64 cells, used a single mixed voxel and covered 24 h before
and 96 h after dosing. Job elapsed time includes launch and validation
overhead. Analysis includes event processing and scratch cleanup.

| ARC job | Wells | Queue | Native simulation | Analysis | Job elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11802935, dose series | 8 | 1 s | 259.4 s | 43.3 s | 5 min 12 s |
| 11802954, paired controls | 6 | 1 s | 196.0 s | 32.5 s | 3 min 56 s |

The two jobs used 9 min 8 s of allocation time in total. This is too
small a design to infer the cost of a full plate. Use
[scratch storage](well-study.md) when only the tables and events need to survive.
