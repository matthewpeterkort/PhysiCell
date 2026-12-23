# Why AU565 daughters start copying DNA together

**The dominant untreated failure is the decision to enter S phase.** In
the first generation after dosing, 259 of 260 simulated daughters started
replicating within 12 hours of birth. The remaining daughter left the
domain. In the released untreated tracks, 59 of 296 daughters crossed
the G1 reporter boundary by that age. The model also underestimates
time in S/G2 and sends too many treated cells into irreversible death.

The study does not identify a unique missing molecule. The evidence
points to how the mother prepares for division, what her daughters
inherit, and whether each can defer replication and resume it later.
The first task is to separate these processes experimentally in the
model. There was no parameter search, fitted delay, or dose-specific
death rule in this investigation.

## What we compared

[Gross et al., Methods and Figures 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
seeded 25,000 AU565 reporter cells per 24-well plate well. Treatment
began 24 h later after a switch to supplemented FluoroBrite. The
single-agent experiment included a medium and drug refresh at exposure
hour 48, three biological replicates and four image locations per well.
The authors followed cells for 96 h at 30 min intervals. Their
clover-HDHB reporter and nuclear marker distinguished G1 and S/G2.
Manually tracked families exclude cells near borders and certain
abnormal nuclei. The authors also discuss the limitations of interpreting
their fitted phase subdivisions as biological events.

The [reduced protocol](../examples/flat_well/gross_tile.py#L20) used
64 cells and seed 17 in each of eight matched wells, scaling area and
assumed 0.8 mL fill to 486400 µm² and 0.002048 mL. One voxel supplied
a common medium. The cells occupied separate positions. Repeating
vehicle with a 2 × 2 mesh left the count at dosing, 47.5 h and 95.5 h
unchanged. That test cannot resolve vertical transport, attachment,
air–liquid exchange or well-edge behavior in a full plate.

Plating used only the untreated [workbook](https://github.com/meyer-lab/DrugResponseModel.jl/blob/377638d2adde53065f995255a8636bd17b1a6cf4/data/CCDurations.xlsx)
pairs and uniform cycle ages. This is a synthetic plating distribution.
It does not measure the reporter derivative's starting molecular state.
The treatment outcomes were kept out of construction. There were 130
live cells at dosing. The model counted S, G2 and M together. The
reporter transition, first origin firing and first nucleotide incorporation
are different events. Direct comparison to a fluorescence threshold
requires a reporter model or a separate synthesis measurement.

[Extract the released tracks](../examples/flat_well/au565_lineage_intervals.py)
from the [authors' spreadsheets](https://github.com/meyer-lab/tHMM/tree/5efb3ea1d8c00733d34ff8bb80ca71772495c3e0/lineage/data/LineageData).
Re-extraction reproduced the 6,488 saved intervals byte for byte.
Select immediate daughters of cells present at dosing, born by exposure
hour 47, and follow each for 48 h after birth. In the simulator use
[the anchor-time cohort](../python/physicell/lineage.py#L359-L379) and
join on cell ID **and generation**. Some mothers divided before dosing.
Treat death as a competing event and keep cells that do not divide.
No selected track was censored before the 48 h cutoff. A daughter's
own division ends her record even when a descendant reuses her ID.

| Untreated cohort | Left G1 by age 12 h | Left G1 by age 24 h | Divided by age 48 h | Alive in G1 at 48 h | Alive in S/G2 at 48 h | Died before division by 48 h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released tracks, 296 | 59 | 218 | 206 | 21 | 53 | 16 |
| Simulation, 260 | 259 | 259 | 259 | 1 | 0 | 0 |

The three plates separately gave 19/124, 17/80 and 23/92 by age 12 h.
Moving the observed cutoff to 13 h gives 75/296. A one-hour observation
shift cannot account for the difference. A variable delay between the
reporter and actual synthesis remains possible. Among cells crossing the
boundary by age 48 h, the observed time was 17.90 ± 7.19 h versus
10.96 ± 0.21 h simulated (mean ± sample SD). This comparison includes
entries that never completed division. The earlier complete-cycle
comparison answers a different question.

## Why the model is synchronized

### One preparation step dominates initiation

[The replication profile](../examples/flat_well/profiles/components/replication-control.yaml)
requires 25,000 prepared origins. Two helicase complexes per origin
mean a daughter needs 50,000 complexes, or 0.000083027 fmol. At the
configured maximum loading rate of 0.0000002 fmol/min, the fastest
possible loading time from empty is 415.1 min. Free MCM concentration
and competition for ATP extend that time. These inputs are synthetic.

[Division](../src/simulation/population/storage/chemistry/resident.h#L185-L235)
unloads the helicase, halves every ordinary internal chemical amount
and starts one random firing exposure per daughter. [Cell volume](../src/simulation/population/lifecycle/commit.cpp#L24-L48)
also halves, so division alone produces no sister difference in those
concentrations. This profile supplies no asymmetric inherited damage
or collapsed-fork gaps. A shared field and identical kinetics further
reduce differences. All **129 pairs that stayed inside the domain**
entered S in the same minute within each pair.

The [substep](../src/simulation/population/phenotype/chemistry/advance.cpp#L74-L102)
uses committed loading, with kinase concentrations sampled at substep
opening. [First firing](../src/simulation/cell/replication/forks/progress.h#L50-L83)
integrates the combined rate per site times the number of licensed sites.
The [cycle owner](../src/simulation/population/phenotype/cycle/control.h)
then commits entry. For the 259 daughters that entered, the first image
in S showed 25,000–25,040 prepared sites. Immediately before entry
the cyclin A term supplied a median 92.0% of the modeled firing rate.
These are 30 min snapshots, not direct measurements of enzyme activity.

A useful scale check freezes the last pre-entry concentrations and
evaluates the hazard at 25,000 loaded origins. Multiply that count by
the sum of the two concentration-dependent firing rates, then apply
the CHK1 inhibition factor. The median hazard was 398.6 per minute.
The mean wait at that hazard is 60/398.6 = 0.15 seconds. The analogous
value with only the slow route is 2.00 seconds. Even the lowest of
the 246 slow-route estimates gives a 99.3% probability of first firing
in one 0.25 min substep. These are exponential waiting-time estimates
for an eligible origin population. They do not measure time to finish
copying DNA, observe fluorescence or execute a phenotype update.

**Counterfactual checks** used the same seed and numerical rates. The
eligible cohorts can change because interventions start before dosing.
The S column gives the median for daughters with a recorded S exit.

| Existing intervention | Entered S by age 12 h | Median S duration | Live at 95.5 h |
| --- | ---: | ---: | ---: |
| Both kinase routes | 259/260 | 7.22 h | 1,907 |
| Only the CDC7 and cyclin E route | 246/246 | 14.00 h | 761 |
| Only the cyclin A route | 259/260 | 7.23 h | 1,905 |
| Disable the CHK1 effect on new starts | 259/260 | 7.22 h | 1,907 |
| Disable basal fork stalling | 260/260 | 7.08 h | 1,917 |
| Remove the extra licensing minimum | 4/4 | No completed S among these four | 130 |
| Disable loading | No eligible daughters | No eligible daughters | 96 |

Turning off the minimum lets cells initiate with very few sites.
Loading is restricted to G1. Those cells carry too few active forks
into S and struggle to finish. Turning off loading still permits
previously seeded S/G2/M cells to finish the first cycle. Neither
intervention is a biological recommendation. Removing cyclin A's
firing contribution slows copying while leaving G1 tightly grouped.
The bypass alone cannot explain the missing variation.

### The two kinase routes are not independent in this example

[PR 17](https://github.com/matthewpeterkort/PhysiCell/pull/17) describes
synthetic kinetic inputs and leaves validation open. [The first
implementation](https://github.com/matthewpeterkort/PhysiCell/commit/54f30b954f35d8102f059c3bc72f57052d90ecfb)
and [the follow-up](https://github.com/matthewpeterkort/PhysiCell/commit/6e8da53a60e409924b6c59671f58cde73d5d672e)
added the assay, checkpoint and firing machinery. The [design record](well-drug-response-plan.md#c-separate-cdk-activity-commitment-and-dna-synthesis)
specifically sought to preserve alternative routes. The local renewal
and fork-capacity work came later. No review discussion established
that the example's kinase identity or rates apply to AU565.

[Upadhya et al.](https://www.nature.com/articles/s41467-026-75804-0)
distinguished CDC7 with cyclin E–CDK2 from an alternative involving
APC/C–Cdh1 inactivation and cyclin A–CDK1. The [example assembly](../examples/flat_well/profiles/components/renewal.yaml#L149-L153)
spends CDK2 on **both** complexes. The [cell profile](../examples/flat_well/profiles/epithelial.yaml)
binds p21 and p27 to the E complex. The A complex can still trigger firing.
The two routes also share a common firing regulator list. Only the
early route has an explicit phosphorylation occupancy.

A one-cell, 24 h control used the same initial G1 state in both versions.
Both had an independent CDK1 pool with the same initial amount as the
numerical CDK2 pool. In one version it was unused. In the other, the
cyclin A assembly, inventory tag and turnover product used CDK1.
Each deprivation zeroed the specified starting kinase and its renewal,
when present. These are molecular availability checks, not simulations
of a selective drug. The readout was actual nucleotide incorporation.

| Unavailable kinase | Shared CDK2 | Separate CDK1 partner |
| --- | --- | --- |
| None | Copied DNA | Copied DNA |
| CDC7 | Copied DNA | Copied DNA |
| CDK2 | Blocked | Copied DNA |
| CDK1 | Copied DNA | Copied DNA |
| CDC7 and CDK1 | Copied DNA | Blocked |
| CDC7 and CDK2 | Blocked | Copied DNA |
| CDK1 and CDK2 | Blocked | Blocked |

This distinction is expressible in existing chemistry. It does not show
which route AU565 uses. The current late term responds directly to a
named pool. The description of independently regulated MCM phosphosites
in the cited work is more detailed than this approximation.

### A pause after birth and a delay inside S are different

[Spencer et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4001917/)
observed daughters that resumed cycling and daughters that spent variable
time at low CDK2 activity. [Maternal replication stress](https://pmc.ncbi.nlm.nih.gov/articles/PMC5533606/),
[growth and Rb dilution](https://pubmed.ncbi.nlm.nih.gov/32703881/) and
[density-dependent signaling](https://pubmed.ncbi.nlm.nih.gov/34320337/)
suggest distinct upstream causes in other cell systems. The
[AU565 lineage analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC9671968/)
found evidence for persistent and changing response states. It does
not assign them to specific molecules.

At age 12 h, 33/148 observed sister pairs disagreed on G1 exit.
For 139 pairs with an unrelated comparison in the same field, plate,
generation and six-hour birth window, disagreement was 23.0% within
pairs and 32.8% across families. At age 24 h it was 21.6% and 39.5%.
These are descriptive contrasts using [the existing matching method](../examples/flat_well/au565_sisters.py).
They support partial similarity with real variation. Shared environment
and shared lineage can both produce similarity.

The numerical example retains cyclin A–CDK across mitosis. The median
concentration in the last image before division was 115.7 nM, versus
115.5 nM at the first daughter image. [Geley et al.](https://pubmed.ncbi.nlm.nih.gov/11285280/)
observed early mitotic cyclin A loss in another human-cell system. For
a targeted control, add a mitosis-only copy of the existing bound
cyclin A turnover reaction at its original maximal rate, without the
APC/C–Cdh1 regulator. Release its CDK partner and use the existing
selective degradation accounting. This probes bound cyclin loss only.
It does not reproduce the APC/C–Cdc20 system.

| Mitogen schedule | Additional mitotic loss | S by age 12 h | Divided by age 48 h | Live at 95.5 h |
| --- | --- | ---: | ---: | ---: |
| Continuous | Off | 259/260 | 259/260 | 1,907 |
| Continuous | On | 260/260 | 260/260 | 1,913 |
| Remove at dosing | Off | 260/260 | 24/260 | 304 |
| Restore at refresh after removal | Off | 260/260 | 24/260 | 543 |
| Remove at dosing | On | 256/260 | 0/260 | 268 |
| Restore at refresh after removal | On | 256/260 | 0/260 | 468 |

The medium intervention switches only the configured mitogen between
its original value and zero. The histories matched through the
pre-refresh sample. Of 257 cells already in S at refresh, 232 subsequently
divided with restoration versus 16 without. All 260 eligible daughters
had started S by age 12 h even during withdrawal without the additional
turnover. The strongest response in this test occurs **after initiation**.
Withdrawal from plating is different again. It left only 96 cells at
dosing and no eligible first daughters born by hour 47.

An explicit low-activity state can control reactions in the standalone
[checkpoint](../src/simulation/cell/fate/checkpoints/entry.h). Both
[Python](../python/physicell/chemistry.py#L440-L468) and [native setup](../src/engine/setup/chemistry/network.cpp#L167-L186)
reject combining that checkpoint with fork-controlled entry. The
rejection was reproduced through both entry points. This protects a
single owner of S entry. It also means the built-in quiescent state
cannot currently control a distinct reaction program in this fork model.
Continuous inhibition through chemical regulators already works.
A long G1 reporter interval alone does not diagnose quiescence.

## Where nucleotide supply changes the drug response

At dosing the original profile had made 1,639 fmol of dCTP, put
358 fmol into DNA and retained 1,281 fmol free. The inventory
residual stayed below one part per million relative to production.
All 130 cells held enough free dCTP to pay the cytidine share of
one genome copy. The median covered 2.64 copies and corresponded
to 3,220 µM averaged over the cell volume. Traut's compilation
reports a 29 µM mean across dividing cells. In a separate study of
MCF-7 breast cancer cells, untreated cells contained 3.7 pmol per
million cells. These are independent scale checks for the numerical
example. The AU565 reporter derivative's starting pools are unknown.
[Traut](https://pubmed.ncbi.nlm.nih.gov/7877593/)
· [MCF-7 DCTPP1 study](https://link.springer.com/article/10.1007/s00018-019-03250-x)

The sustained profile supplies a synthetic 0.1 mM CDP precursor.
It imported 5,314 fmol before dosing and retained 3,660 fmol as CDP.
The reduction and phosphorylation reactions run throughout the cycle.
Through dosing, 67% of dCTP had been produced outside S phase. A diagnostic
run recorded the same reactions by phase and reproduced the exact
untreated lifetimes. The supplied example originally exercised
precursor renewal after a small founder culture exhausted its CDP.
[Medium and renewal profile](../examples/flat_well/profiles/components/renewal.yaml)
· [Cell reactions](../examples/flat_well/profiles/epithelial.yaml)
· [Founder control](protein-study.md#follow-daughters-through-replication)

| Vehicle intervention at dosing | First difference in sampled live count | Live at 47.5 h | Live at 95.5 h |
| --- | ---: | ---: | ---: |
| Original | — | 575 | 1,907 |
| Stop final dCTP production | 23.5 h | 364 | 364 |
| Stop CDP reduction | 24 h | 372 | 372 |
| Remove external CDP precursor | 55.5 h | 575 | 1,020 |

The pre-dose chemical amounts and counts matched. All 130 cells
present at dosing divided even with production cut completely. Stopping
CDP reduction left about 22 fmol of dCDP that could still be converted.
The numerical cut used the unused drug channel in vehicle wells,
with its transport disabled. A separate control restored CDP reduction
at 48 h. dCDP accumulated while dCTP production remained flat. Opening
ATP concentration determines mass-action reaction requests, while
translation can spend ATP recharged during the same substep. Stopping
bulk protein synthesis at the refresh restored 1,928 fmol of
production within 30 min. This establishes competition under the
current update. Translation control under nutrient stress is a separate
physiological question. [Energy allocation](../src/simulation/cell/chemistry/allocation.h)
· [Translation under nutrient stress](https://pmc.ncbi.nlm.nih.gov/articles/PMC4395874/)

At 10 nM, restricting CDP reduction to S cut free dCTP at dosing
from 1,281 to 181 fmol and increased early analog incorporation
4.5-fold. At 47.5 h, the observed live population was 1.38 times
the starting count. The original profile reached 2.71 and the
restricted profile fell to 0.015. Untreated wells reached 575 cells
in both cases. The first apoptotic commitment in the restricted
10 nM well moved from 16.36 to 7.93 h after dosing. All 208 deaths
recorded by 95.5 h in this arm were preceded by caspase-linked
commitment. Blocking analog incorporation in the S-restricted 30 nM
well preserved all 575 live cells at 47.5 h. The controls distinguish
precursor depletion from analog incorporation and execution.

### Four-base replication support

The old model finished at the same minute with no dATP, half a round's
supply, and twice the required supply. The optional
`additional_nucleotides_per_bp` fork setting now names the other
required internal pools and their amounts per template base pair.
The limiting base constrains copying and gap repair. Replacing dCTP
with an analog still costs the other bases. The same three cases now
copy zero, half, and the full template with the new setting. The
fixed composition applies to all copied or repaired tracts and uses
average base fractions. The standard profile still uses one pool.
[Python input](../python/physicell/chemistry.py)
· [Native input](../src/config/cell/chemistry/network.cpp)
· [Material accounting](../python/physicell/well_material.py)
· [Fork update](../src/simulation/cell/replication/forks/progress.h)

The mechanism allows a direct dATP perturbation. It matters because
gemcitabine depleted over 85% of dATP within eight hours in the
published MCF-7 experiment, where the authors reported no significant
dCTP change. The AU565 study did not measure its own nucleotide pools.
[MCF-7 gemcitabine study](https://aacrjournals.org/clincancerres/article/7/8/2581/200201/Radiosensitization-by-Gemcitabine-in-p53-Wild-Type)

## Remaining mechanisms and how to distinguish them

| Gap | Evidence and next discriminating check |
| --- | --- |
| Sustained, reversible arrest in S/G2 | At 10 nM, 285/356 observed daughters were alive in S/G2 at age 48 h, compared with 0/212 in the original model. At 30 nM, turning off execution kept cells alive, but only 8/220 daughters remained in S/G2/M at age 48 h, compared with 103/126 observed. Check fork slowdown, persistence and restart before selecting an apoptosis model. The assay profile uses fixed restart and collapse rates and CHK1 controls new starts only. The engine now accepts separate signals for restart and collapse. [Fork recovery evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC6369309/) |
| Nucleotide production and breakdown | Couple shared RNR activity to the four precursor pools. Represent dATP feedback, distinct synthesis and salvage, and catabolic products explicitly. The extra base requirements exist now. The four-pool production model still needs assembly and testing. Run matched RNR inhibition and reversible replenishment and observe each pool and ongoing synthesis. [Human RNR study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5819950/) · [Nucleotide turnover study](https://www.nature.com/articles/s41467-025-56208-y) |
| Variable recovery after birth | 59/296 observed untreated daughters left G1 by age 12 h, compared with 259/260 simulated. Use molecular renewal and a reversible pre-S state compatible with fork-owned S entry. Check sister timing and timed mitogen removal and restoration at the same age. |
| Exposure and metabolic supply | A shared voxel cannot represent the depth of the experimental well or oxygen exchange. Check transport across the medium depth, ATP demand response and depletion separately. The published work leaves the actual working volume and starting cell-state chemistry open. |

For turnover, the [optional DCTPP1 profile](../examples/flat_well/profiles/dctp-turnover.yaml)
provides a matched absent-enzyme and finite-enzyme pair. It uses
published purified-enzyme kinetics and a synthetic starting abundance.
dCTP hydrolysis makes dCMP and pyrophosphate, so the cytidine ledger
continues to close. AU565 enzyme abundance, regulation and salvage
are open inputs. [Purified enzyme measurements](https://www.nature.com/articles/oncsis201510#Tab1)

### Checkpoint behavior to test first

Compare a supply shortfall with analog incorporation at the same
incorporation rate. After supply restoration, a shortage-only fork
can resume copying. An analog-blocked fork must first clear or bypass
the obstruction. Report the times of first synthesis, persistent
stall, resumed synthesis, S exit and irreversible commitment.
A viable cell in S should continue to count as live throughout
the interruption. Use a blocked execution control to check
whether the transport, synthesis and checkpoint inputs alone can
maintain the pause. Match daughter age across wells and retain
cells that have yet to divide.

In the original configuration, `firing_regulators` affect new
origin starts. Existing active fronts request material at the
configured speed. The scarcest configured base can clip the
withdrawal. A stalled cohort leaves at fixed restart and collapse
rates. Neither rate read the repair state. The optional
`restart_regulators` and `collapse_regulators` now let the model
author define the two responses independently. The correction
uses the existing fork cohort and adds no per-cell state. The
synthetic test restores an external signal after existing forks
have stalled. A later assay profile needs an independently supported
signal for a cleared or persistent obstruction.
[Fork implementation](../src/simulation/cell/replication/forks/progress.h)
· [Gemcitabine checkpoint evidence](https://pubmed.ncbi.nlm.nih.gov/20160494/)

The matched 10 nM execution-off arm finished with 448 live cells at
47.5 h, or 3.45 times the dosing count. The reporter study had 1.38 times
the dosing count. The simulated S/G2/M fraction was 41%, versus 71% in
the observed S/G2 bin. All 260 eligible simulated daughters divided by
age 48 h. This rules out excessive execution as a complete explanation
for the missing sustained pause in this profile.

The matched DCTPP1 control lowered the total free dCTP at dosing from
1,281 to 1,113 fmol and produced 168.5 fmol of dCMP. At 10 nM the live
count at 47.5 h changed from 352 to 336, with zero eligible daughters
alive in S/G2/M at age 48 h in either arm. At 30 nM both wells reached
zero live cells by 47.5 h. These are single-seed diagnostics and the
starting enzyme abundance was a synthetic input.

### Timing and independent measurements for the 10 nM arm

In job 11804148, the median interval from S entry to S exit was
7.22 h for 259 vehicle daughters with recorded exits and 12.22 h
for 260 daughters exposed to 10 nM with execution disabled. The
longest recorded treated S phase was 17.32 h. Every completed
cycle divided 3.75 h after S exit because this profile specifies
180 min in G2 and 45 min in M. The AU565 reporter combines S and G2.
Its lineage data constrain the combined interval and leave the split
undetermined. At age 48 h, 190 of 356 treated daughters were still alive
and had spent at least 24 continuous hours in the S/G2 reporter state.
The longest comparable simulated interval from S entry to division was
21.07 h. The observed count is a lower bound because late entrants can
still reach the same duration after the cutoff.

The stored material ledger gives a separate check. In the 30 min
window ending 2 h after dosing, the original 10 nM profile incorporated
12.90 fmol of natural nucleotide versus 13.03 fmol in vehicle.
The S-restricted supply profile incorporated 12.16 fmol in the same
window with execution disabled. Any change that affects only G2 can
retain late-phase cells but leaves that early synthesis discrepancy
untouched.

| Independent observation | What it constrains |
| --- | --- |
| ML-1 leukemia cells accumulated in S after 24 h at 10 nM gemcitabine. After 4 h, about 70–80% of the S-phase population showed increased γH2AX. [Ewald et al., Figures 1 and 2](https://aacrjournals.org/mct/article/6/4/1239/235206/H2AX-phosphorylation-marks-gemcitabine-induced) | At the same nominal dose, an independent system shows early replication stress and accumulation in S. γH2AX is a marker response. Its positive fraction does not count stalled forks or establish an AU565 rate. |
| In MCF-7 and MCF-7/Adr cells, dATP fell below 15% of control at 8 h on the study's IC10 exposures. The authors reported no significant change in the other three dNTPs. [MCF-7 study, Figure 2](https://aacrjournals.org/clincancerres/article/7/8/2581/200201/Radiosensitization-by-Gemcitabine-in-p53-Wild-Type) | A CDP-only production model can miss the nucleotide that actually limits copying. Follow the four concentrations separately and compare incorporation against substrate loss. |
| Most affected forks were still stalled 24 h after washout from a 2 h, 2 µM pulse. Cells could resume overall DNA synthesis through new origin firing. [Jones et al., Figure 1D](https://aacrjournals.org/mct/article/13/10/2412/128821/BRCA2-and-RAD51-Promote-Double-Strand-Break) | Track restart of existing forks separately from copying at new forks. Under a constant hazard with no competing exit, a 24 h median is 0.00048135 per minute. The numerical epithelial example uses 0.008 per minute, which implies an 86.6 min median under the same assumptions. The pulse data set the scale for a sensitivity check in a different exposure and cell system. |
| Human breast cell lines can regulate the G2-to-M transition through inhibitory CDK1 phosphorylation after DNA damage. [Phospho-CDK1 measurements in breast and lung cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC7070093/) | A separate damage-responsive G2 gate has a physical interpretation. A joint DNA-content and DNA-synthesis observation can distinguish it from reduced synthesis before adding a G2 gate to this assay. |

The [restart sensitivity profile](../examples/flat_well/profiles/components/fork-restart-sensitivity.yaml)
makes the rate editable through normal study configuration. It brackets
the original rate with the transferred scale and the zero-restart limit.
This intervenes at every stalled fork, including vehicle and pre-dose
cells. This comparison uses the original cohort calculation, which
applies a common exit rate. The optional
[separate recovery model](settings-reference.md#recovery-from-shortage-and-incorporated-analog)
can distinguish nucleotide shortage from persistent blocks produced by
drug incorporation.

At 10 nM, the 24 h restart half-life produced 123 of 156 first daughters
alive in S/G2/M at age 48 h and 32 divisions. The original rate gave
zero retained in that bin and 260 of 260 divisions. The paper has 285
of 356 retained in S/G2 and 23 divisions. The slower rate reduced the
47.5 h whole-well population from 448 to 208, versus 130 at dosing in
both arms. That is 1.60 times the count at dosing with the slower rate,
compared with 1.38 in the paper. The matched vehicle was 559 cells
with the slower rate and 575 with the original rate at 47.5 h.
The treated slow-restart well still had at least 193 of 208 live cells
in S alone, above the paper's 71% in combined S/G2 at that time.
Execution was disabled for these sensitivity controls. The apparent
agreement in a single daughter outcome leaves other readouts discrepant.

As a second numerical check, the existing synthetic DNA fiber example
applied the published 2 µM, 2 h pulse followed by washout. The tracer
estimated that 0.0004% of initially labeled forks had stalled and yet
to restart at 24 h after washout with the original rate. With the
slower rate it estimated 47.3%. This is an inferred fraction from
cohort fluxes. It is not a fiber measurement. In the slow case, an
estimated 17,324 new origins fired over the full run while the original
cell's copied template grew from 1.1% at washout to 2.1% 24 h later.
A restart rate alone cannot identify how much new DNA is copied by
new origins, restarted forks, or forks that remained active.

The zero-restart AU565 arm held all 124 eligible treated daughters
in S at age 48 h. All 260 eligible vehicle daughters still divided.
The treated population plateaued at 192 cells from 47.5 to 95.5 h.
With the 24 h half-life at 47.5 h, the combined S/G2/M fraction was
93.75%. The original rate gave 41.07%, and the paper measured 70.74%
in S/G2. Whole-well retention and retention of a birth-selected cohort
are distinct constraints. None of the three settings satisfied both
the lineage and population observations.

ARC job 11804173 completed all six AU565 sensitivity wells in
5 min 43 s. The pulse job, 11804175, completed the original-rate and
24-hour pairs before reaching its wall limit during the optional
zero-rate pair. Both diagnostics reused the existing CUDA executable.

### Separate shortage and obstruction in the simulator

The optional [fork recovery profile](../examples/flat_well/profiles/components/fork-recovery.yaml)
assigns independent rates to shortage recovery, shortage collapse,
analog repair and analog collapse. Refeeding restores intact forks.
Excision and replacement transfer bound analog to a named internal
pool while maintaining the copied length. Both unavailable nutrients
and an inactive repair regulator can prevent repair. These are cohort
averages and do not assign stalls to genomic coordinates.

The native paired intervention restores substrate, then activates
repair after a checkpoint. Only the shortage cohort recovers after
substrate restoration. The analog cohort starts recovering after
repair activation. Free, bound and excised drug balance. The model
also retains the two cohorts when replaying the checkpoint.

In the 64-cell diagnostic on ARC, job 11804192, the synthetic settings
produced a mean of 9,707 analog-blocked forks per living cell at 24 h
after 10 nM dosing. The mean due to nucleotide shortage was below one.
By 95.5 h the treated well had both cohorts. The vehicle had only
shortage stalls at that time. The normalized drug ledger residual
stayed below 1.35 parts per million. These are simulated mechanism
readouts with synthetic rates and execution disabled. The measured
AU565 assay does not establish the fork counts or repair rates.

The 25,000-cell active-S benchmark used six alternating runs per setting
on one A100. The median for 90 steps was 0.486 s with four-base replication
and 0.505 s with separate fork recovery enabled. This short run measured
the stepping overhead and used vehicle medium. It did not measure the
cost of extensive analog repair at full well scale.

### Test reversible G1 entry in a two-daughter well

The previous epithelial profile let a small amount of cyclin A–CDK2 fire
origins while p21 was suppressing cyclin E–CDK2. The corrected synthetic
profile lets p21 bind both CDK2 complexes. Free kinase phosphorylates
Treslin, which recruits TopBP1 and supports origin firing. The CDC7 and
cyclin A routes still contribute separately. The profile also represents
CDK2-driven loss of active APC/C–Cdh1, stabilization by Emi1, and mitotic
cyclin A turnover. The rates and the treatment of p21-bound cyclin A as
a turnover substrate are model assumptions.
[p21 inhibition](https://pubmed.ncbi.nlm.nih.gov/11076534/),
[Treslin phosphorylation](https://pmc.ncbi.nlm.nih.gov/articles/PMC3115804/),
[distinct firing routes](https://www.nature.com/articles/s41467-026-75804-0),
[Emi1 feedback](https://www.nature.com/articles/s41586-018-0199-7),
[mitotic cyclin A turnover](https://pubmed.ncbi.nlm.nih.gov/18471975/).

Mitogen now drives transcription of `CCND1`. The daughters inherit a
share of the mother's transcript and p21 pools. The model uses an
effective translation rate for the cyclin D kinase complex and an
effective transcript source and decay. The paired native check withdraws
mitogen before division, restores it in one arm, and changes the
mother's initial p21 amount independently. It verifies that the
transcript, cyclin D kinase, free cyclin E–CDK2 and the Treslin–TopBP1
complex increase after restoration before detectable DNA synthesis.
More inherited p21 delays DNA synthesis after restoration. These
tests exercise a configurable mechanism with synthetic inputs. AU565
needs its own evidence for birth pools, turnover rates and kinase usage.
[Maternal mitogen and stress memory](https://www.nature.com/articles/nature23880),
[p21 and CDK2 after division](https://pubmed.ncbi.nlm.nih.gov/24075009/),
[AU565 genotype](https://www.cellosaurus.org/CVCL_1074).

In the matched high-p21 withdrawal case on an A100, removing the
Treslin–TopBP1 coupling let a daughter copy DNA by the 80-minute
sample. With the coupling present, both daughters still had zero new
DNA at the 140-minute sample.

### Recheck the Gross assay after the G1 profile change

ARC job 11804210 reran the 64-cell vehicle and 10 nM gemcitabine wells
using the same seed, plating, dosing schedule, and fork recovery settings
as job 11804192. Apoptosis execution was disabled in both jobs to isolate
replication. These are whole-tile native phase readouts from a single seed.

| Readout | Released tracks | Prior profile | Revised profile |
| --- | ---: | ---: | ---: |
| Vehicle daughters leaving G1 by age 12 h | 59/296 | 259/260 | 208/208 |
| Vehicle daughters dividing by age 48 h | 206/296 | 259/260 | 0/208 |
| 10 nM daughters alive in S/G2 at age 48 h (simulation bin includes M) | 285/356 | 124/184 | 144/144 |

Median completed S duration in the simulated vehicle rose from 7.22 to
49.13 h while median G1 fell from 10.90 to 10.63 h. The profile slowed
copying after entry and failed to shift untreated G1 timing. At 47.5 h
after dosing, the revised vehicle had 71.4% S/G2/M and the 10 nM well
had 100%. The released mean fractions were 50.6% and 70.7% respectively.
The absolute clock and birth-selected cohort report different quantities.
[Gross et al., Methods and released data](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/#Sec12)

The paper bins cells using nuclear-to-perinuclear clover-HDHB
fluorescence. Native phase bins answer a different question. The optional
[HDHB reaction profile](../examples/flat_well/profiles/components/hdhb-reporter.yaml)
tracks a conserved reporter amount moving between nucleus and cytoplasm.
[The observation settings](../examples/flat_well/profiles/components/hdhb-observation.yaml)
read each compartment's concentration and classify its ratio. They can
be passed to `gross_study.py` with `--add-profile` and `--observation`
respectively. The ratio approximates uniform cytoplasmic signal in the
perinuclear ring. The source did not provide the original numeric cutoff,
field boundaries or AU565 export and return rates. The example values
exercise the measurement path. They are synthetic and do not set the
biology's G1-to-S transition.
[HDHB transport](https://pmc.ncbi.nlm.nih.gov/articles/PMC452586/),
[CDK specificity](https://pmc.ncbi.nlm.nih.gov/articles/PMC5790185/)

ARC job 11804213 scored both synthetic fluorescence bins and native
phase events in the same wells. By age 12 h the synthetic reporter
classified all 208 vehicle daughters and all 144 treated daughters as
S/G2 at least once. In the vehicle, 18 daughters already had an S/G2
call in their first image. For the other 190, the median reporter
crossing led native S entry by 9.61 h. The last native G1 image had a
median of about 24,581 loaded origins, close to the configured 25,000
origin minimum. With this optical calibration, localization did not
explain the model's premature entry. Native S and the ratio remain two
separate observations.

The base profile binds, phosphorylates and dephosphorylates Rb, then
partitions it at division. It has no Rb source. The optional
[Rb renewal profile](../examples/flat_well/profiles/components/rb-renewal.yaml)
adds an S-phase source through the existing amino acid and energy budget.
Bound turnover releases E2F. G1 growth can lower stored Rb concentration
between sources. The synthesis law is a synthetic approximation of
replenishment in S/G2/M and scales with the example's translation volume.
It does not establish the size dependence of Rb synthesis in AU565.
[Rb perturbations in human mammary epithelial cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC7489475/)

In ARC job 11804219, the same vehicle well with this source had 22 of
104 daughters enter native S by age 12 h. The original tracks had
59 of 296 reporter transitions by that age. This input was a mechanism
probe at synthetic rates and was not fitted to the tracks. At age
48 h, 35 of the 104 simulated daughters were still in G1 and 69 had
entered S without dividing. None divided. The observed untreated
cohort had 206 divisions by that age. No daughter crossed the
synthetic HDHB threshold in this arm, even though there were
native DNA synthesis events. The apparent native G1 agreement
therefore does not carry over to the paper's reporter measurement.
The native integration check verified the ATP debit during S and
preservation of the E2F partner during Rb turnover.

The matched 10 nM replicate in job 11804222 produced 100 eligible
daughters. Twenty-two entered native S by age 12 h. At age 48 h,
65 had entered S and 35 remained in G1. None divided and none crossed
the synthetic reporter threshold. Rb renewal delayed both arms and
left little drug-specific contrast at these settings.

At fixed Rb rates, omitting the shared Treslin–TopBP1 firing multiplier
in ARC job 11804221 let 60 of 256 vehicle daughters divide by age 48 h.
All 256 entered S by age 12 h, and median S was still 35.4 h among
completed cases. Relieving the multiplier aids replication but also
reintroduces synchronized early entry. The ablation is a causal
diagnostic, and the factor remains in the epithelial profile.

The optional [S-phase Rb feedback profile](../examples/flat_well/profiles/components/rb-s-phase-feedback.yaml)
lets cyclin E–CDK2 and cyclin A–CDK2 phosphorylate Rb and release E2F
after native S entry. This represents the experimentally observed
handoff to S-phase kinases. It keeps Rb renewal, the early and late
origin routes, and the fluorescence observation independently
configurable. The profile groups Rb phosphoforms and uses synthetic
rate constants.
[Chung et al., timed CDK4/6 and CDK2 inhibition](https://pmc.ncbi.nlm.nih.gov/articles/PMC7189330/)

In ARC job 11804224, this feedback let 25 of 100 vehicle daughters
enter native S by age 12 h. Seventy-five entered by age 48 h and
none divided. The synthetic HDHB threshold still gave zero
crossings in the selected cohort. The native perturbation
test verified conditional E2F release and conserved Rb
and E2F. The feedback did not rescue copying under these
conditions. The study's fluorescence bins cannot identify AU565
late-origin activation or distinguish slow copying from residence
in G2. Independent DNA incorporation and kinase measurements
would distinguish those explanations.

### Locate the failure within S phase

I joined the saved ARC lifetimes and molecular snapshots by stable cell ID
and generation. For each selected daughter still in native S, I used the
first image in the 30-minute window starting 24 hours after its individual
S entry. I subtracted that daughter's last pre-S `dna_nucleotide` plus
`dna_analog` measurement before dividing by the configured target of
4.085 fmol. These columns are material ledgers. Division apportions the
incorporated material and resets current-round progress. The median
inherited material in these cohorts was already equivalent to 75% of a
new round. Comparing the raw amount to the target would give a false
impression that the daughters had nearly finished a new round.
[Snapshot columns](../src/output/snapshot_cells.cpp#L286) ·
[Division reset](../src/simulation/cell/replication/state.h#L198)

| Arm | Daughters still in S with a sample | Median fired origins | Median active forks | Median new DNA as share of template |
| --- | ---: | ---: | ---: | ---: |
| G1 update, vehicle | 208 | 102.68 | 200.35 | 5.14% |
| Rb renewal, vehicle | 72 | 1.21 | 2.36 | 0.068% |
| Rb renewal, 10 nM | 68 | 1.23 | 0.47 | 0.017% |
| Rb renewal plus S-phase feedback, vehicle | 78 | 1.22 | 2.39 | 0.068% |

None of the sampled vehicle daughters reached the 12,000-fork cap or
registered any nucleotide-starved forks in that window. The 10 nM arm
had a median of 1.90 analog-blocked forks. In the Rb vehicle, the order
of magnitude of incorporation follows directly from the active cohort.
At the configured 1,200 bp per fork per minute, holding 2.36 forks
active for a day covers about 0.068% of the 6 Gbp template. This is a
scale check using a representative fork count. The native lineage
records zero S exits by age 48 hours in all four arms. The current
vehicle failure occurs before G2 and originates in the very small
number of new origins fired after S entry.
[Fork demand and supply](../src/simulation/cell/replication/forks/progress.h#L122) ·
[S-exit condition](../src/simulation/population/phenotype/cycle/control.h#L39)

### Separate entry from continued origin activation

| Control or readout | Current path | Next matched check |
| --- | --- | --- |
| First origin firing | The Python and YAML fork inputs name early and late kinases. Native setup packs the kinase indices and shared firing regulators. A discrete draw commits the first origin in G1. | Use the same seed and input state in both arms. Require identical first-origin and first-incorporation events when the intervention starts after entry. |
| Continued firing | The same regulator list scales new origins in S. In the example, it includes phosphorylated Treslin–TopBP1. Active forks then demand each base according to their speed and remaining template. | In a small vehicle control, perturb active S-phase kinase after entry using the existing phase-scoped reactions. Read active kinase in mM, phosphorylated Treslin–TopBP1, new origins and active forks, and newly copied DNA in fmol in that order. Keep speed, licensed sites, medium and base supplies fixed. |
| Fork speed and shortage | Speed is already a separate input in bp per fork per minute, and the engine records shortage and analog-blocked cohorts separately. | Use an independent speed perturbation with the same initiation inputs. Check DNA copied per active fork-minute and confirm that the vehicle still has enough substrates. Repeat the decisive pair at 10 nM only after the vehicle response is understood. |
| Optical readout | The paper reports nuclear-to-ring HDHB and combines S/G2. The simulator can also report native S entry and DNA incorporation. | Report the ratio and native events side by side. For a biological comparison, use AU565 DNA-content and incorporation measurements to separate S from G2, with DNA fibers or an active-fork marker to separate fork speed from fork count. |

Use the existing executable and validate the same inputs through
`ReplicationForks` and direct YAML. Check that a disabled reaction
reproduces the control, that restarting after S entry preserves the
origin and incorporation histories, and that free, incorporated,
bound and excised material reconcile. If the reaction configuration
cannot express an independently measured post-entry intervention,
extend the fork parameters at the existing initiation and elongation
call sites. Keep the fork state as the owner of the transition and
preserve the existing shared-regulator behavior for old inputs.
[Python fork inputs](../python/physicell/chemistry.py#L261) ·
[YAML parser](../src/config/cell/chemistry/network.cpp#L130) ·
[Native packing](../src/engine/setup/chemistry/network.cpp#L167) ·
[Phase dispatch](../src/simulation/population/phenotype/chemistry/advance.cpp#L67)

DNA-fiber measurements in HeLa Kyoto cells independently counted forks
and measured their speed. MCM reduction in a human-cell perturbation
reduced access to dormant origins under replication stress. Those
experiments support treating origin activation and elongation as
distinct controls. The Gross study supplies no AU565 fork count,
elongation speed, or S-specific kinase kinetics. A matched numerical
intervention can identify a limitation of this profile with synthetic
inputs while those biological values remain unknown.
[Chagin et al., DNA-fiber and live imaging](https://www.nature.com/articles/ncomms11231) ·
[Ge et al., MCM perturbation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2113033/) ·
[Gross et al., imaging methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)

## Matched S-phase intervention results

**In the high-Rb daughter model, sustained cyclin A–CDK2 is sufficient
to restore firing.** Adding one S-phase E2F translation target produces
a rescue through the existing cyclin A pathway. The starting profile
renews Rb in S, partitions E2F between daughters at division and lacks
an E2F source. Free E2F drives cyclin A synthesis. As kinase activity
falls, the synthetic model loses both direct initiation activity and
the Treslin–TopBP1 signal that multiplies the initiation rate. Blocking
cyclin A–CDK2 assembly only during S abolished the rescue from E2F.
This establishes a causal dependency in this profile. The AU565 route
remains an experimental question.

### Same history through entry

ARC jobs 11804385, 11804389 and 11804395 used the same centered mitotic
founder, seed 17, scaled medium, 30-minute image clock and synthetic
0.0014 fmol of free Rb plus 0.0002 fmol of Rb–E2F at plating.
The high Rb load approximates twice the first daughter sample in the
earlier Rb run. The first exploratory founder with the usual low
Rb load produced one cycling daughter and one that never entered S.
That case did not reproduce the failure. The high-load case gave
two stalled S-phase daughters. The high-load case is an explicit
synthetic challenge. It is excluded from the 64-cell plating recipe.

The control, direct kinase release, faster forks and E2F source had
identical saved cell histories up to the last pre-S frame. In all four
arms daughters were born at minute 45, entered S at minutes 796 and 797
and first incorporated nucleotide at 796.5 and 797.5. First-origin
times also matched exactly. The active-fork demand, MCM loading rule,
CDP supply, ATP budget and random seed were common to the four arms.
Availability can diverge as the cells spend resources.

| Intervention | Active A–CDK2 (nM) | Treslin–TopBP1 (nM) | Additional origins | Active forks | New template copied | S duration (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0.119 | 0.027 | 28 | 57 | 0.375% | Neither exited |
| Faster forks | 0.119 | 0.027 | 28 | 57 | 0.515% | Neither exited |
| Release A–CDK2 in S | 47.59 | 4.35 | 12,027 | 11,725 | 71.27% | 8.28 |
| Translate E2F in S | 7.85 | 3.13 | 769 | 1,521 | 3.53% | 25.31 |
| Translate E2F, block A–CDK2 assembly in S | 0 | 0.024 | 23 | 46 | 0.312% | Neither exited |
| Limit Cdh1-mediated cyclin A loss to G1 | 4.13 | 1.77 | 318 | 629 | 1.89% | 46.75 |
| Limit loss and translate E2F | 86.89 | 4.38 | 7,291 | 11,805 | 30.27% | 11.18 |

Values are medians of two daughters at the first sample 6 to 6.5 h
after S entry, except duration, which uses native events through
minute 7200. Counts after the first origin represent cohort means.
Additional origins subtract the first initiation. New DNA uses the
current-round replication progress in fmol divided by the 4.085 fmol
target. Speed alone increased copying by the expected factor of
1.375. Native S entry was preserved to the minute in both restricted
turnover arms. Their first-origin draws shifted by under 0.000004 min
because restriction to G1 also removes the Cdh1-dependent loss in
the mother's M phase.

The simulated HDHB ratio first crossed below 1 at daughter age 12.75 h
with kinase release and 15.75 h with E2F. The control, faster forks
and blocked-assembly daughters never crossed. Using these synthetic
optical calls as the onset of DNA synthesis would miss the observed
native onset near age 12.5 h.

### Configurable controls and evidence

Use the existing protein-renewal, Rb, HDHB, replication-control and
fork-recovery profiles with CDP reduction restricted to S. Apoptosis
execution is off for every comparison. Add the following optional
components with `study = study.with_profile(path)` or use the resolved
native YAML from the experiment. The [native regression](../tests/python/integration/test_protein_synthesis_run.py)
checks the matched entry and downstream effects in a single-founder well.

* [Kinase release](../examples/flat_well/profiles/components/s-kinase-release.yaml)
  preloads 0.02 fmol of inactive complex. A first-order transfer at
  0.001 per minute in S conserves both protein identities. Rate zero
  leaves the reserve inert. This artificial intervention tests sufficiency.
  It spends previously supplied protein and can run out across generations.
* [S-phase E2F](../examples/flat_well/profiles/components/s-e2f.yaml)
  adds one target to the shared translation budget at the same nominal
  source rate as synthetic Rb. It costs 437 residues and 1,748 ATP
  equivalents per protein. The blocked control preserves assembly in
  G1, G2 and M. [G2 clearance](../examples/flat_well/profiles/components/g2-e2f-clearance.yaml)
  adds a free E2F tagging reaction and selective loss of the tagged
  inventory. These synthetic inputs test published effects of E2F
  expression in Rat-1 cells and cyclin F-dependent E2F clearance in
  other human cells. [Rb and E2F perturbations](https://pmc.ncbi.nlm.nih.gov/articles/PMC317048/)
  · [E2F clearance](https://pmc.ncbi.nlm.nih.gov/articles/PMC6588466/)
* [Restricted turnover](../examples/flat_well/profiles/components/g1-cyclin-a-turnover.yaml)
  limits both Cdh1-regulated cyclin A complex loss reactions to G1.
  Separate mitotic turnover remains active. This tests an idealized
  switch suggested by [APC/C–Cdh1 imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC6649667/).
* The speed-only control changes `speed_bp_per_min` from synthetic
  1,200 to 1,650, transferred from [HeLa Kyoto fibers](https://www.nature.com/articles/ncomms11231).
  [TICRR perturbation in U2OS](https://pmc.ncbi.nlm.nih.gov/articles/PMC4358407/)
  increased initiation with stable fork speed. Both the route and
  magnitude in AU565 remain open.

The [AU565 CDK2 depletion experiment](https://link.springer.com/article/10.1186/1471-2407-14-32)
reported 25.8% less BrdU incorporation across a culture. An
[AU565 synchronization study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11145169/)
measured G1, S and G2 DNA content after release under IRX4204 or vehicle.
Neither identifies the kinase maintaining firing specifically in AU565
cells already in S. The discriminating measurement would combine
S-phase identification before perturbation with selective CDK2 versus
CDK1 perturbations, new origin counts, fork speed and nucleotide
incorporation in those same phase-defined cohorts. Concurrent HDHB
and a direct replication readout would quantify the optical delay.
The [Gross study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
uses an S/G2 reporter and does not measure these kinetic quantities.

### Matched 64-cell vehicle and gemcitabine wells

All arms used the same plating file, seed 17 and medium changes.
All 32 founders plated in G1 entered S at the same simulation minute
across arms. Some founders were already in S when plated. An
intervention in their S phase can alter division times, inherited
proteins and the population present at dosing. The following cohorts
therefore measure downstream population effects. The two-daughter
experiment above isolates the direct effect with matched histories.

| Arm, vehicle / 10 nM | Eligible daughters | Native DNA synthesis by age 12 h | HDHB S/G2 by age 12 h | Native S exit by age 48 h | Division by age 48 h |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released tracks | 296 / 356 | Unmeasured | 59 / 87 | Unmeasured | 206 / 23 |
| Control | 104 / 100 | 22 / 22 | 0 / 0 | 0 / 0 | 0 / 0 |
| Faster forks | 132 / 128 | 19 / 19 | 0 / 0 | 0 / 0 | 0 / 0 |
| Kinase release | 256 / 156 | 97 / 88 | 77 / 71 | 82 / 0 | 79 / 0 |
| Restrict Cdh1 turnover | 196 / 132 | 66 / 65 | 0 / 0 | 0 / 0 | 0 / 0 |
| E2F renewal | 254 / 130 | 254 / 130 | 254 / 130 | 254 / 0 | 254 / 0 |
| E2F renewal and G2 clearance | 254 / 130 | 254 / 130 | 254 / 130 | 254 / 0 | 254 / 0 |

The population used immediate daughters born within 47 hours of dosing
to mothers present at dosing. HDHB counts include daughters already
below the synthetic nuclear-to-cytoplasmic ratio threshold of 1 on
their first frame. That applies to all 254 vehicle daughters with
E2F renewal, falling to 182 with G2 clearance. Native DNA synthesis
uses the first recorded incorporation. In the kinase-release 10 nM arm
89 daughters entered S by age 12 h and 88 had started copying.

At 6 to 6.5 hours into S, the E2F-renewal vehicle had a median 7,218
active forks and 35.81% copied versus 427 active forks and 5.08%
copied at 10 nM. The treated median included 3,550 analog-blocked
forks. Treatment can inhibit copying once untreated cells can sustain
it. Native G1 timing in the later generations and the HDHB distributions
still disagree with the released tracks. The profiles remain optional
diagnostics. No rate was fitted to the Gross curves.

ARC A100 jobs were 11804386 (release), 11804387 (control), 11804388
(speed), 11804392 (E2F), 11804397 (clearance) and 11804398 (restricted
turnover). Across the paired wells the largest absolute bath residual
divided by the larger of total supplied amount or 1 fmol was below
0.000009. Job 11804394 passed the native regression. Job 11804396
replayed the portable single-founder E2F input.
