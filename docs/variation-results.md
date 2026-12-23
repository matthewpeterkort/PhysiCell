# What the matched wells showed

The [synthetic variation controls](biological-variation.md) changed the
molecular state and the number of daughters that died or divided.
The study's within-family differences remain unexplained.

## Baseline and reference

The [Gross experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
is a retrospective comparison. Its released intervals describe reporter
states. The simulator also records DNA incorporation and exit from S.
The [cohort definition](biological-heterogeneity-plan.md#what-the-evidence-supports)
compares daughters born by exposure hour 47, followed to age 48 hours.
The three competing outcomes are divided, dead, or alive without division.

| Condition | Scored pairs | Pairs with different outcomes | Pairs with one death |
| --- | ---: | ---: | ---: |
| Released vehicle | 148 | 35 | 6 |
| Released 10 nM | 178 | 22 | 8 |
| Simulated vehicle, seeds 17, 29, 41 | 127, 127, 127 | 0, 0, 0 | 0, 0, 0 |
| Simulated 10 nM, seeds 17, 29, 41 | 50, 49, 49 | 0, 0, 0 | 0, 0, 0 |

All six simulations used the same 64-founder plate in ARC job 11804773.
At seed 17 the treated cohort had 18 deaths in nine pairs. The released
treated cohort had 18 deaths among 356 daughters. Equal numerators conceal
both the denominator difference and the different pairing of deaths.

## BAX inventory and daughter shares

Every plate starts with 0.0128 fmol of free BAX. A variable plate redistributes
the same amount among the same cells. At division the unequal arm assigns
55% or 60% to one sister and the remainder to the other. Only the free pool
uses this rule. The assay recomputes the eligible cohort in each well.
Changing the number of selected daughters can change the observed death
fraction even if an individual cell's response stays the same.

| Starting BAX | Daughter shares | Treated daughters | Copied by 12 h | Deaths by 48 h | Pairs with different outcomes |
| --- | --- | ---: | ---: | ---: | ---: |
| Constant | Equal | 100 | 86 | 18 | 0/50 |
| Constant | Sampled | 98 | 85 | 16 | 0/49 |
| Variable | Equal | 100 | 87 | 14 | 0/50 |
| Variable | Sampled | 100 | 89 | 14 | 0/50 |
| Variable, recruitment blocked | Sampled | 130 | 130 | 0 | 0/65 |

The constant arms used ARC jobs 11804782_0 and 11804782_1. Jobs
11804803_2 through 11804803_4 used the final variable plate generator.
Both plates use simulator seed 17. The final synthetic sampler normalizes the sampled weights to the specified total. The constant and variable inputs were checked against the archived plate hashes. All 254 selected daughters in each
vehicle arm divided within 48 hours.

Across the 113 divisions observed over the full variable, sampled-share
treated run, 113 pairs differed in free BAX and pore abundance at some
common frame. Eleven pairs differed in active caspase-3. These comparisons
count any difference in stored values, including floating-point rounding.
They include divisions outside the age-selected cohort. The largest relative
BAX inventory residual over the four unblocked comparisons in both doses
was below 0.0135% in FP32. Blocking BAX recruitment eliminated deaths in this configuration. It also changed which mothers divided, so this comparison does not estimate a death rate.

### Why the treated sisters agreed

In the variable BAX plate with sampled shares, the 50 scored pairs all
differed in free BAX and pore abundance at a shared live frame. **None of
the 50 differed in cytosolic cytochrome c, active caspase-3 or DNA copied**
at those frames. The 11 caspase differences above were outside this cohort.
The original well and its replay had identical native lineage and fate logs.

In the last image before division, the seven mothers whose daughters both
died already had cytosolic cytochrome c and active caspase-3. Those mothers
came from four founders. The 43 other mothers had neither signal. Their
largest sampled pore abundance was 0.475 pore equivalents. The smallest
sampled peak among the seven was 3.26. These are 30-minute samples.

The [whole-pore rule](../src/simulation/cell/fate/apoptosis/intrinsic.h) allows
only complete pores to conduct. At division the [chemistry owner](../src/simulation/population/storage/chemistry/resident.h)
resets target cleavage, gives each daughter her own random threshold and
halves chemical amounts unless a partition rule overrides that pool.
Only free BAX had such a rule. Both sisters inherited the same activated
proteins. In this profile loaded Apaf continues activating caspase-9, which
continues activating caspase-3. Neither loaded Apaf nor active caspase-9 has
a configured removal reaction. XIAP binding to caspase-3 is reversible.

ARC jobs 11804820 and 11804821 used the same 64 founders, seed 17, 10 nM
exposure and 48-hour daughter follow-up. Every intervention below is a
synthetic diagnostic. For the first five rows all mother and daughter IDs,
generations, birth times, sampled maternal peak pore amounts and last
pre-division cytochrome c and active caspase-3 measurements matched.

| YAML arm | Change from control | Pairs | Both died | One died | Both divided |
| --- | --- | ---: | ---: | ---: | ---: |
| control | Original variable plate with sampled free BAX shares | 50 | 7 | 0 | 0 |
| mothers | Recruit BAX only in generations 0 and 1 | 50 | 7 | 0 | 0 |
| split3 | Give one sister all active and XIAP-bound caspase-3 | 50 | 7 | 0 | 0 |
| split60 | Split five activated pools together 60/40 | 50 | 7 | 0 | 0 |
| split | Give one sister all five activated pools | 50 | 0 | 7 | 0 |
| daughters | Recruit BAX only in generation 2 | 65 | 0 | 0 | 0 |
| continuous | Let fractional pores conduct | 50 | 8 | 0 | 0 |
| no_stall | Disable analog-induced fork stalling and its associated repair | 127 | 0 | 0 | 127 |

The five pools were `cytosolic_c`, `loaded_Apaf`, `active9`, `active3`
and `XIAP_C3`. The extreme split conserved each pool and isolated the
inherited signal. In all seven affected pairs only its recipient died.
There is no evidence here for a biological 100/0 split. Restricting BAX
recruitment to generations 0 and 1 left the two native logs byte-identical.
All 14 dying daughters were generation 2. One of the 50 pairs was generation
1 and therefore retained recruitment in this control.

In the control, sisters died 25 to 314 minutes apart. Two pairs differed
at age 12 hours and none at 24 or 48 hours. Daughter 171 died at age 487
minutes. Her sister 85 began copying at 627.25 minutes and died at 801.
In total 89 daughters copied DNA, 11 died before copying and none exited S.
All 100 were HDHB-positive on the first image, so crossing times are
left-censored.

### The separate division discrepancy

In the [released interval recount](biological-heterogeneity-plan.md#what-the-evidence-supports),
14 of the 22 differing treated pairs had one division and one living,
undivided sister. Seven had one death and one living, undivided sister.
One had a death and a division. The [Gross study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/)
measured reporter localization. These pair counts are our reanalysis.

The 86 surviving simulated daughters had copied 3.3% to 10.9% of the
configured target at the last image before age 48 hours. Median active and
analog-blocked fork counts were 153 and 3,549. The target is 4.085 fmol of
cytidine nucleotide equivalents. Removing the analog stall route changed
which mothers divided. All 254 selected daughters in that arm then matched
vehicle by ID, birth minute and division age. In vehicle all 127 pairs had
identical within-pair incorporation, S exit and division times.

The BAX challenge introduces no direct differences in fork repair, drug
activation or nucleotide competition. The analog stall control tests the
whole well from plating and cannot identify which of those quantities
varies in AU565. To distinguish them, follow DNA incorporation and fork
restart after washout alongside active drug and dCTP measurements. To test
the inherited death signal, measure mitochondrial release and caspase
activity across division in the same families. Neither conclusion warrants
fitting the example or assigning fates at random.

## Recovery controls

The [four-arm rerun](biological-variation.md#separate-caspase-turnover-from-replication-recovery)
used identical 64-cell plates, synthetic BAX variation, seed 17 and one
A100 per arm. ARC job 11804845 ran the baseline and caspase turnover arms.
Job 11804842 ran dormant origins and the combination. The baseline treated
lineage and cell fate logs matched the earlier run byte for byte. The
optional dCK and MRE11 perturbations were tested separately.

At 10 nM the selected daughters had these outcomes by age 48 hours.
DNA copied is the median percentage of the configured target among
survivors at the last 30-minute frame at or before that age.

| Mechanisms added | Daughters | Began copying | Deaths | Pairs with one death | Median DNA copied | S exits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 100 | 89 | 14 | 0/50 | 4.65% | 0 |
| Caspase turnover | 130 | 130 | 0 | 0/65 | 5.26% | 0 |
| Dormant origins | 100 | 91 | 22 | 6/50 | 6.85% | 0 |
| Both | 130 | 130 | 0 | 0/65 | 7.71% | 0 |

No treated daughter divided by the cutoff. In the dormant-only arm the
six surviving sisters in mixed pairs all died later. Caspase turnover
changed which mothers divided, so the 130-daughter arms have different
eligibility from the 100-daughter arms. The turnover profile changes both
caspase-9 residence and XIAP-associated caspase-3 inactivation. The well
comparison cannot assign the entire effect to either reaction alone.

With turnover enabled, the same 130 daughter lineage paths, keyed by
founder and retained or new daughter at each division, copied more DNA
with dormant firing. The median within-path increase was 2.45 percentage
points. Birth times can differ. The combined arm had medians of 915 local
starts, 258 active forks and 4,948 analog-blocked forks at follow-up.
Starts accumulated while many forks remained blocked. The two arms had
122 and 126 first-frame HDHB positives respectively. The remaining eight
and four daughters had observed crossings by age 12 hours.

All four vehicle arms had 254 selected daughters, all of whom divided.
Dormant firing also responds to basal stalls. It changed the final vehicle
population from 1,307 to 1,326. Across the eight wells, maximum relative
inventory drift for Apaf, cytochrome c, caspases 9 and 3, and XIAP was
below 0.001% including removed material. The synthetic inputs demonstrate
model behavior. They do not estimate AU565 survival or repair rates.

## Mitogen withdrawal and restoration

ARC jobs 11804790 and 11804791 used the same transcript plate, empirical
share table, p27 profile, translation switches, inherited expression capacity,
and seed 17. Both arms withdrew mitogen at minute 1440. At minute 4320,
one arm restored the supply. All recorded channel rows matched through
that image in each dose pair. These interventions differ from the BAX
comparison. Use the two rows within each dose to assess restoration.

| Dose and supply | Daughters | Copied by 12 h | First frame positive | Witnessed HDHB crossing by 12 h | Divided by 48 h | Live cells at well endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vehicle, withdrawn | 58 | 8 | 0 | 34 | 0 | 154 |
| Vehicle, restored | 58 | 8 | 0 | 34 | 8 | 222 |
| 10 nM, withdrawn | 44 | 0 | 0 | 20 | 0 | 140 |
| 10 nM, restored | 44 | 0 | 0 | 20 | 0 | 140 |

Restoration changed untreated division. The treated daughters illustrate why
a reporter crossing alone cannot establish that a cell copied DNA. All
scored sisters still agreed on the three-category outcome.

### Optical sensitivity

Changing the threshold from 1 to 0.8 and retaining one image per hour
changed 163 of 290 optical upper bounds in the seed 17 baseline treated
well. All native event columns and all source file hashes stayed identical.
The two changes were applied together.

## Local exposure

In ARC job 11804797 the 64-cell mixed well had 24.92 nM mitogen everywhere
at minute 30. With the same uptake law the resolved well had 23.07 to
26.50 nM at cell positions. Disabling uptake left the resolved well at
40 nM. The 25,000-cell synthetic geometry reached 31,250 cells by minute
180. Four non-overlapping fields accounted for the complete population at
minutes 0, 30, 40 and 180 in job 11804811. This short run checks the field
and sampling path. The full Gross protocol has a different horizon.

## Scope of the evidence

The paired perturbations used one event seed. Only the baseline used three.
The simulations provide no independent biological replicates. No parameters
were estimated from the outcome curves. Distinguishing unequal partition
from divergent synthesis requires measurements of both daughters at birth
and again through turnover, along with their local exposure. Separating
reporter behavior from DNA replication requires a direct incorporation
measurement in the same cohort. The archive has regional channel means
and lacks the masks needed for resegmentation.

## Fork response and protein renewal

The [rerun guide](stress-response.md) describes the two profiles. The endpoint is daughter age 48 hours. Each arm starts with 64 founders. The denominator counts both daughters of eligible maternal divisions after dosing through exposure hour 47. Changing the intervention at plating can change that denominator. These are separate whole protocols with synthetic kinetics. No rate was selected against the Gross curves.

| 10 nM simulation | Seed | Eligible | Native S exits | Divided | Live reporter S/G2/M | Dead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting polymerase only | 17 | 130 | 0 | 0 | 130 | 0 |
| Starting polymerase only | 29 | 130 | 0 | 0 | 130 | 0 |
| Starting polymerase only | 41 | 130 | 0 | 0 | 130 | 0 |
| Renewable polymerase and protection | 17 | 134 | 39 | 15 | 119 | 0 |
| Renewable polymerase and protection | 29 | 130 | 47 | 17 | 113 | 0 |
| Renewable polymerase and protection | 41 | 130 | 47 | 18 | 112 | 0 |

The [released tracks](au565-daughter-state-audit.md#recheck-the-gross-assay-after-the-g1-profile-change) give 285/356 alive in reporter S/G2 and 23/356 divided at 10 nM. Reporter localization does not time native completion of DNA synthesis. In seed 17 with renewal, 24 daughters had left native S without dividing by the cutoff. They still contributed to the positive reporter bin. The vehicle discrepancy remains large. All 254 selected vehicle daughters divided versus 206/296 in the released tracks. The simulated treated wells lack the observed deaths.

In the seed-17 starting-pool run the median last measurement before age 48 h was 34.19% of the template. The earliest observed S exit was at age 51.38 h. By the end of the well 34 of the same daughters had exited S and 24 had divided. Later observation times vary by birth, so these counts have unequal follow-up. With renewal, 132/134 divided by the end. DNA progress at the 48 h sample had a median of 83.10% among the 119 still alive and undivided. The latter median excludes the 15 completed divisions.

### Which change mattered?

At seed 17, refining the mesh from 2 × 2 to 4 × 4 kept S exits at 0/130. Adding variable polymerase and protector pools and grouped division shares without renewal gave 0/130. Enabling renewal with the original founder fields gave 42/136. Keeping polymerase production while turning off protector production gave 40/134. Keeping protector production while turning off polymerase production gave 0/130. Keeping POLH production but blocking recruitment at stalled fronts also gave 0/130. Job 11809331 independently repeated these three single-input controls through the public recipe. The effect depends on the synthetic POLH supply and its ability to reach a blocked front. The experiment does not measure the enzyme abundance or its use at blocked forks.

The mechanistic comparison uses ARC A40 jobs 11809276, 11809278, 11809284, 11809296 and 11809331 with executable 11809275. The initial response plate hash starts with `e58e7a185786` and the expanded renewal plate with `aeab771a3af9`. Use the separate within-plate controls for attribution. The original response job 11809261 lost eligible births because FP32 could strand terminal gaps smaller than a representable pool debit. Do not use that job to infer arrest.

### Verification and limits

- The four corrected baseline arms in 11809237 and 11809250 retained the original plate, counts and deaths. Median copied fractions for variable BAX, timer, dormant origins and both were 4.65%, 5.26%, 6.86% and 7.71%. The original dormant arm rounded to 6.85%. Removing zero, one or both sisters kept 65 expected pairs and reported zero, one and two missing daughters.
- The mixed sender and receiver test checks signal mass, export, reception and exchange. The seven-day restoration wells in 11809284 started all 16 challenged cells in S in each arm. All three final intracellular ATP totals were zero. These wells cannot distinguish durable G1 withdrawal from a reversible pause. Confirm prechallenge G1 and adequate energy throughout the chase before interpreting this comparison.
- Job 11809288 started 25,000 cells for 20 min. Replay at minute 12 matched final IDs, replication progress, engaged fronts, gaps, dCTP and chromatin accessibility for all 25,390 final cells. Five warmed loop medians were 0.498 s before the extensions, 0.506 s with extensions disabled and 0.498 s enabled. Output rose from 172.55 to 199.59 MB. This short sequential check cannot establish throughput under sustained drug stress. Device memory peaks and launch counts remain unmeasured.
- Remaining validation includes independently supported kinetic ranges, a sustained G1 rechallenge, a full-well time course, matched labeled-fork experiments under combined interventions and the full dose series. A controlled chromatin reporter verifies occupancy mechanics. The current results cannot identify a chromatin mark or establish senescence in AU565.

## Damage response

These comparisons use the [damage response inputs](damage-response.md). Each 64-cell well represents a fraction of a 25,000-cell well at the same nominal density. A simulation seed changes the random stream. The frozen plate and nominal medium stay the same. The three seeds share that plate, so they do not represent independent biological replicates.

### A numerical defect resembled drug-induced arrest

In ARC job 11810325, 72 of 252 eligible daughters at 10 nM had never started S by age 48 hours. All 72 retained a gap from their mothers. The median was 6.19 bp. All four free pools were present. Turning off collapse eliminated this group. A six-bp native example failed because the FP32 debit for a small tract could round to zero. The G1 entry rule required full payment, so it blocked the daughter indefinitely.

The fork-response path now carries the small remainder with the other repair debits. It charges every required base, closes the gap and leaves new-round progress unchanged. The six-bp GoogleTest checks both insufficient and sufficient supply. It failed before the change and passes in FP32 and FP64. This correction applies to profiles with fork-response state. The legacy path without those balances still requires representable debits.

| First daughters by age 48 h | Eligible | Began copying | Exited S | Divided | Died | Live with HDHB S/G2 call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Released vehicle tracks](au565-daughter-state-audit.md#what-we-compared) | 296 | Unknown | Unknown | 206 | 16 | 53 |
| Released 10 nM tracks | 356 | Unknown | Unknown | 23 | 18 | 285 |
| Seed 17, 10 nM before correction | 252 | 180 | 180 | 180 | 0 | 72 |
| Seed 17, 10 nM after correction | 252 | 252 | 252 | 252 | 0 | 0 |
| Seed 17, 10 nM after correction without dCTP inhibition of activation | 122 | 122 | 33 | 12 | 0 | 3 |

The last two rows are ARC job 11810366. The corrected vehicle had 254 divisions in 254 daughters. All 734 eligible treated daughters divided across seeds 17, 29 and 41 with the original feedback. Without feedback in seed 17, 89 remained in native S while only three surviving daughters had a positive reporter call. Removing feedback also changed which mothers divided. The two treated cohorts cannot be interpreted as a paired daughter intervention.

### Opening state and turnover

Every S founder in the empty-reserve seed-17 plate died before dosing, 26 in each well. None of the other founders died before dosing. Turning off ATR sensing removed this loss. A synthetic opening reserve for 30 minutes of copying reduced the median number of stalled forks among S founders at minute 30 from about 2,704 to 53. The vehicle then had no deaths in any of three seeds. A one-minute reserve failed. The 30-minute input is a diagnostic choice, with no measured AU565 equivalent. See jobs 11809966, 11810094 and 11810366.

The [cytidine turnover profile](../examples/flat_well/profiles/components/cytidine-hydrolysis.yaml) tests transferred [SAMHD1 catalytic constants](https://pmc.ncbi.nlm.nih.gov/articles/PMC6205433/) with a synthetic enzyme inventory. Adding both cytidine substrates to the licensing example killed 24 founders before dosing in both wells. A G1-only hydrolysis challenge avoids that loss. [Measurements in other cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC6110608/) support activity in S too. Neither limiting case establishes the cellular turnover rate.

### Withdrawal

In jobs 11810167 and 11810234 each arm had two synthetic G1 founders. Continued p16 inhibition of cyclin D or continued silencing of CCND1 kept both viable in G1. Early and late release each produced viable progeny. With the oxidative challenge and intact BH3 induction both cells died before the mitogen challenge. With inducible BH3 suppressed, oxidative feedback alone allowed both cells to divide even without interruption. The combined silencing and oxidative control retained withdrawal until release. These interventions show a reversible block in this example. Neither the standalone oxidative loop nor an AU565 senescence claim passed the test.

### Retrospective fit

The [two-input search](damage-response.md#replay-the-retrospective-plate-1-fit) improved the 10 nM growth curve. It failed to reproduce the population's fluorescence or the mixture of daughter outcomes. The calibrated control is opt-in. ARC jobs 11810527 and 11810544 used the same plate and CUDA executable as the corrected comparison. The threshold was applied to saved fluorescence channels after the native runs.

| Error at 10 nM | Before, plate 2 | Fitted, plate 2 | Before, plate 3 | Fitted, plate 3 |
| --- | ---: | ---: | ---: | ---: |
| Mean absolute error in count relative to dosing | 0.417 | 0.113 | 0.448 | 0.068 |
| Mean absolute error in HDHB S/G2 fraction | 0.189 | 0.485 | 0.190 | 0.506 |

| Daughters at age 48 h | Eligible | Began copying | Still in native S | Exited S | HDHB S/G2 and alive | Divided | Died |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vehicle, three seeds | 680 | 680 | 17 | 663 | 48 | 448 | 0 |
| Vehicle, released tracks | 296 | Unknown | Unknown | Unknown | 53 | 206 | 16 |
| 10 nM, three seeds | 278 | 278 | 276 | 0 | 4 | 0 | 2 |
| 10 nM, released tracks | 356 | Unknown | Unknown | Unknown | 285 | 23 | 18 |

The study's S/G2 calls are fluorescence classifications. They cannot establish how many daughters were replicating. A cell with stalled forks can lose the kinase signal that drives the synthetic reporter. The implementation has only two CDK2-dependent export reactions and a constitutive nuclear return. [Other-cell experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5790185/) implicate CDK1 complexes too. The current result does not demonstrate that a missing CDK1 route caused the disagreement.

Check HDHB localization against concurrent PCNA patterns or pulse incorporation in the same tracked daughters. Distinguish ongoing copying from stalled DNA and completed S. Measure intracellular dCTP and dFdCTP before interpreting a growth-derived inhibition scale. The four-base example supplies precursors during S and lacks measured cell-cycle-dependent turnover. The two-substrate SAMHD1 control changes the opening state enough to cause pre-dose loss. A good growth fit can conceal errors at both steps.

### Dose transfer

The selected scale remained at 400 µM and the nuclear-to-ring cutoff at 0.749 for every dose. The starting profile used 10 µM and 1.0. These runs used the same opening reserve and compound exposure schedule. The extra doses were excluded from both fitting objectives. Results below average the available published plates at 95.5 hours. The last frame has two contributing plates for vehicle and 10 nM. ARC job 11810580 ran the six extra fitted conditions. Jobs 11810544 and 11810469 supplied the starting-profile comparisons.

| Gemcitabine (nM) | Seeds | Relative live count, study | Relative live count, fitted |
| ---: | ---: | ---: | ---: |
| 0 | 3 | 3.37 | 4.30 |
| 0.25 | 1 | 3.37 | 4.25 |
| 1 | 1 | 3.26 | 3.45 |
| 2.5 | 1 | 3.12 | 2.99 |
| 5 | 1 | 2.51 | 2.02 |
| 10 | 3 | 1.52 | 1.44 |
| 30 | 1 | 0.48 | 1.26 |
| 100 | 1 | 0.38 | 1.00 |

At 5 nM, 125 of 126 eligible simulated daughters were still in native S at 48 hours. None divided by then, compared with 81 of 226 in the released tracks. At 100 nM the entire well had 18 deaths between 356 and 1,156 minutes after dosing. The 30 nM well had 12 deaths. Neither well had any deaths after the refresh at exposure hour 48. The late population decline is missing. Track persistent fork damage, activated checkpoint kinases, BH3, mitochondrial permeabilization and caspase activity in these same lifetimes before assigning a missing death route. This comparison cannot determine whether late damage formation, cellular sensitivity to that damage or the execution model is responsible.

The starting profile with equal dosing and the original 10 µM feedback scale gave 140 divisions among 390 eligible daughters at 10 nM. The fitted profile gave zero among 278. Each condition selected a different cohort because it also affected the mothers. Rescoring the same fluorescence channels at the fitted cutoff preserved every native synthesis, S exit, division and death count in all twelve vehicle and 10 nM comparisons. Those outcomes respond to drug activation and cell state. The classification threshold alone cannot correct them.

The fitting grid was finite. Plate 1 count errors at 10 nM decreased monotonically from 0.565 to 0.326, 0.138, 0.069 and 0.028 across the five tested inhibition scales. The direction is informative, while the numerical optimum remains unidentified. Treat the fitted profile as a counterexample to validating on cell count alone.

### Timing of death

[Gross et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) reported delayed apoptosis during gemcitabine exposure and proposed accumulating DNA damage. The [released lineages](au565-daughter-state-audit.md#what-we-compared) distinguish early and late death. At 10 nM, 11 deaths occurred by exposure hour 48 and 137 afterward across families starting with 374 cells. At 30 nM the corresponding counts were 31 and 150 from 200 starting cells. Descendants count toward deaths. These are cumulative events per starting cell, not individual death probabilities.

**Engine audit.** In a native competition test, four terminal analogs were excised with zero available nuclease turnover. Delayed terminal repair now waits for the same capacity used by exposed-tract degradation. Tests exercise zero, scarce and excess enzyme. The seed-17 fitted wells at 10 and 100 nM retained their lineage outcomes after the fix. Only fractional origin firing timestamps differed in the lifetime tables, by less than 0.000004 minutes. Increasing chemistry substeps from four to eight and sixteen also left all 110 eligible 10 nM daughters in S at age 48 h. ARC jobs 11810905 and 11810947.

**Where the original response fails.** At 10 nM the original seven deaths had a median first sampled analog stall at exposure hour 1, whole BAX pore at hour 7 and active caspase-3 at hour 7.5. All seven died before hour 24. In the selected daughters the median remaining procaspase-9 at age six hours was below one molecule equivalent. [Finite caspase-9 residence](https://pmc.ncbi.nlm.nih.gov/articles/PMC2711187/) provides a reason to test replacement. Supplying procaspase-9 alone moved depletion to procaspase-3 and produced 45 deaths, all by hour 40. Supplying both precursors at the original cleavage rate eliminated the treated population. Those interventions alone failed the timing test.

**Reporter and death.** [ATCC, Figures 4–5](https://www.atcc.org/-/media/product-assets/documents/panels/cell-biology/breast-cancer-p53-hotspot-mutation-cell-panel.pdf?rev=5f3759c84c934c509cde17c2b190ca15) reported R175H and reduced p21 induction in parental AU565 with etoposide. The reporter line under gemcitabine remains uncharacterized here. Removing p53 transactivation and supplying procaspase-9 yielded 237 HDHB-positive daughters out of 314 at age 48 h across three seeds, with zero deaths. Removing only p21 production under the same renewal condition gave 163 of 246 and 26 deaths. No eligible daughter divided in either condition. A separate [PCNA-coupled p21 turnover](https://pubmed.ncbi.nlm.nih.gov/30943414/) test changed free p21 but produced only three positive calls in 112 daughters. The simplified model couples two different processes to p53 and does not identify which is active in these cells.

**Retrospective test.** With [the replay inputs](damage-response.md#test-the-timing-of-death), estimate cumulative active caspase exposure from a nearly noncleaving run. For the four independent sites, the probability of completing cleavage after exposure H is `(1 - exp(-k H))^4`. Weight descendant branches by survival of their ancestors. Compare no effector replacement, one quarter and full replacement over 501 logarithmically spaced rates from 0.01 to 4000 per mM per minute. Minimize squared error in early and late deaths per starting cell for 10 nM plate 006 alone. The best screening result used full effector replacement and k near 1.0393. Replay that setting with native death enabled. The screening calculation approximates event times at the image cadence and ignores feedback from lost cells. Only native reruns count toward the result. Prior runs informed the choice of mechanisms, so other doses are retrospective checks.

### Native timing confirmation

ARC job 11811085 ran the selected model with actual death events in 64-founder wells. The 10 and 30 nM arms used seeds 17, 29 and 41. Their vehicle controls had no deaths. The reduced wells share a single starting plate. Each seed reached 113 or 114 live cells at dosing.

| Dose and source | Cells at dosing | Deaths by 48 h | Deaths after 48 h through 96 h | Median exposure hour at death | Live count at 95.5 h relative to dosing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 nM released | 374 | 11 | 137 | 76.25 | 1.52 |
| 10 nM simulated | 341 | 8 | 131 | 82.97 | 1.18 |
| 30 nM released | 200 | 31 | 150 | 67.00 | 0.48 |
| 30 nM simulated | 341 | 7 | 108 | 83.42 | 1.07 |

The late share at 10 nM was 94.2% versus 92.6% in the released lineages. The median death still came about seven hours late. At 30 nM the observed timing shifted earlier and cumulative deaths per starting cell increased from 0.40 to 0.91. The simulated value decreased from 0.41 to 0.34. This is a failed dose transfer.

The timing of death alone does not explain live counts. In the 10 nM tracks 293 of 374 cells present at dosing divided during observation. Their descendants supplied 145 more divisions. The simulation had 191 divisions among 341 cells present at dosing, and only four subsequent divisions. At 30 nM, 70 of 200 tracked cells present at dosing died, compared with 72 of 341 simulated cells. The larger deficit came after birth, with 111 recorded descendant deaths in the tracks and only 43 in the three simulated wells. Manual lineage selection and whole-population imaging have different denominators.

Among 308 eligible 10 nM simulated daughters, 296 remained in native S at age 48 h, 12 died and none divided. At the last image near that age 159 living daughters were HDHB-positive. The released intervals had 23 divisions, 18 deaths and 285 daughters assigned to S/G2 among 356. A last-frame call and a manually annotated phase interval need not agree when fluorescence reverses. In the vehicle wells 471 of 682 eligible daughters divided. The relative live count reached 4.33, above the observed 3.37.

The next discriminating measurement is the time between first DNA synthesis, persistent fork damage, mitochondrial permeabilization and caspase activation in mothers and daughters at both doses. A slowly cleaved synthetic substrate can delay death after early mitochondrial permeabilization. The lineage times alone do not validate that explanation. The timing profile stays an explicit comparison control.
