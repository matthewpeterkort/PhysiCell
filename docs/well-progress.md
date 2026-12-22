# Culture well implementation record

The [execution plan](flat-well-assay-plan.md#execution-order) owns the dependencies and acceptance checks. Record a check here only after collecting its result. Results from synthetic fixtures describe the model under those inputs. They do not establish cell-line parameters.

## Current state

W0 and W1 passed their matched controls. W2 is active. The baseline revision is `0e6e704` on `feature/cell-shape`. The first experiment compares the same frozen plate before and after a physical medium exchange. A change in live count must reconcile against native events, a change in visible count against the observed lifetimes, and a change in each conserved inventory against actual field transfers. Keep unknown attachment state distinct from a measured zero.

W2 needs the attached state. Develop W3, W4 and W6 before the shared W8 controls. Then exercise W5, W7, W9, W10, W11 and repeat W12 with the integrated configuration. The separate [Python inventory](experiment-capabilities.md) defines workflow opportunities outside these work packages.

## W0 · Untreated controls and balances

| Evidence | Conditions | Observation and interpretation |
| --- | --- | --- |
| Local `build/wells/start.log` | Initial branch, tests named in the plan | 82 Python checks and 58 native molecular checks passed. |
| ARC 11812426, `build/wells/11812426/data` | A40, CUDA FP32, original study with 4 cells, 240 min, seed 17 | Both arms ended at 5 cells. Native times were 0.247 and 0.249 seconds. The fixed-fill tracer restart checks passed. |
| Same job, `controls/controls.csv` | Exposure at minute 120, closed transport, no activation and complete synthetic profile | Intracellular parent was 0, 0.002474 and 0.001015 fmol. Active triphosphate was 0, 0 and 0.036147 fmol respectively. Maximum drug residual in the complete profile was 3.84 × 10⁻⁸ fmol. |
| Original `BathLedger.sample` | Two scheduled fields, pre-exchange images | Only the number of applied operations was observed. Field amounts immediately after an operation were reconstructed from its request. This cannot distinguish a wrong replacement value from uptake during the following interval. |

The scheduled exchange now has an optional field reduction before and after commit. Record the actual concentrations before subsequent uptake or diffusion. The first sham returns a sample to its source voxels without stirring. This isolates the soluble effect. W1 adds state-dependent cell loss. W3 adds unequal changes to fill. Until then a returned sample carries no net fluid or material across the boundary.

### Results

Run [the baseline driver](well-study.md#check-vehicle-handling-and-actual-delivery) with the same executable for all arms. Each run retains exact model inputs and plate hashes. The case list includes 24 vehicle controls, eight paired exposures, eight empty wells and two event checks. The study uses seeds 17 and 29, two or four cells, heights 100 and 200 µm, one-minute images through minute 60 and an exchange at minute 30. The balance tolerance was 10⁻⁵ relative in FP32 and 10⁻¹¹ in FP64 plus a 10⁻¹² fmol floor. The independent cell-free check uses exact values.

| Check | Evidence |
| --- | --- |
| CUDA FP32 and FP64 | ARC 11812565 and 11812567. Both runs closed 5,192 rows over 42 wells each. Maximum absolute residuals were 4.214 × 10⁻⁸ and 6.939 × 10⁻¹⁷ fmol. See `build/wells/<job>/data/baseline/{cases.json,balances.csv,interventions.csv}`. |
| Intervention controls | All eight untreated trios matched through the minute 30 image. Returning the sample preserved all saved payloads through minute 60. Fresh medium first changed the next image. In the four-cell, 100 µm case, mean mitogen rose from 36.448 to 38.224 nM at commit with half replaced. The test rejects a missing sample return and a duplicate replacement value. |
| Native lineage and imaging | At minute 1, ID 0 exited the narrow field and ID 2 died. At minute 10, ID 3 divided, adding ID 4. Both seeds ended with four live cells, one death and one field exit. Native events and imaging are separate. Initial attachment and optical occlusion are unavailable in this baseline. |
| Replay and SYCL | The four native transport tests passed on CUDA FP32, FP64 and SYCL CPU. The empty tracer followed 2 → 4 → 0 µM across restart at 0.5 or 0.625 min. SYCL initially misreported the sum of four voxels despite correct fields. Fixed-order accumulation with bounded readback fixed this, including 4,225 voxels. The SYCL dense pair grid matched all eight CUDA count histories with maximum bath difference 7.28 × 10⁻⁹ fmol. See `build/wells/w0fixed.log` and `build/wells/syclpair`. |
| Cost and compatibility | Native wall time across 42 CUDA FP32 wells totaled 3.03 s. Retained output was 178 MiB. At disabled settings, all 617 corresponding binary and non-timing CSV payloads matched the original pair, with native times 0.241 and 0.242 s. No per-cell or checkpoint storage was added. A recorded field reads back at most 32 KiB per reduction. No speedup is inferred from a single pair. |
| Regression | Local `make -j2 check` and 275 API/tool tests passed, with 12 skipped. Logs are in `build/wells/check-w0.log` and `build/wells/w0api.log`. |

## W1 · Plate retention

The baseline always retains a viable resident through medium replacement. With active cell–cell springs disabled the control pair still has one seeded population and no state for adhesion to the plate. Compare one cell on the surface with one suspended cell at unchanged medium and seed. Require full or zero suspension removal to change the live census by one or zero, with no change to death counts. Verify discarded molecular cargo at native commit and replay the intervention on both sides. Then repeat the W0 trio.

A [settling column study](https://aiche.onlinelibrary.wiley.com/doi/10.1002/btpr.432) measured different velocities across cell lines. [Suspension depletion](https://pubmed.ncbi.nlm.nih.gov/23099065/) followed adhesion separately from rinsing. These support distinguishing arrival, attachment and losses at washing. The example rates remain synthetic.

### Results

| Check | Evidence |
| --- | --- |
| First failure | With the W0 binary the two-solute [attachment experiment](../examples/flat_well/attachment.yaml) retained both cells despite the requested wash. ARC 11812596 and SYCL had no removal event. |
| Mechanism | Plate state tracks free clearance separately from reversible binding. Only elapsed contact time counts toward binding. The same two-state law on 25,000 simulated cells passed the independent probability at 1, ¼ and ¹⁄₁₆ min steps in FP32 and FP64. Each enabled slot uses 8 or 16 bytes. The shared type record kept its original size. |
| Lost cargo | ARC 11812631 removed live ID 0 at minute 2 and retained bound ID 1. Discarded tracer comprised 0.0039994 fmol in the membrane pool and 0.001 fmol in a second pool. No death or lysis occurred. Zero wash probability and omitted wash both retained two. |
| Failed checks and fixes | An early implementation bloated every resident type. Moving parameters into an optional array restored the layout assertions. A later profile using `release` exposed a C string comparison by address. A value comparison and release–reattachment regression fixed it. |
| Coupled wells | [Plate driver](well-study.md#measure-attachment-and-viable-wash-losses), ARC 11812638 FP32 and 11812639 FP64, 24 cases per job. See `build/wells/<job>/data/plate/summary.csv`. After a division, ID 0 was suspended and ID 2 was at the floor at minute 30. With seed 17 ID 2 remained unbound and three cells survived. With seed 29 it was attached and four survived. Neither seed had deaths. The count histories matched across precisions. Peak residuals were 4.214 × 10⁻⁸ and 9.021 × 10⁻¹⁷ fmol. |
| Regression and cost | 60 host molecular tests, 12 native plate cases on CUDA and SYCL CPU including a coincident insertion, restart, slot reuse, death and two daughter fates, 278 Python tests and 12 skipped, host checks passed. FP32 native totals for eight matched fresh and eight washed wells were 0.655 s each. All 15,031 compared W0 binary and non-timing CSV files matched after the extension. |
| Scope | The mixed well uses a reduced vertical clearance. It does not resolve collisions during settling, pipette shear or individual adhesion bonds. Death can retain or release attachment. Changing type preserves state, and existing prohibitions on unsupported fusion or uptake of another cell still apply. |

## W2 · Independent spreading

Compare two physically identical cells just beyond their spherical contact distance. Vary spread area at constant volume and measure the native contact, reaction and division. Then vary surface stiffness and ligand density at the same area. Verify that a force-sensitive consumer sees the change and that disabling the regulator removes the direct response. Repeat with new daughters and after a wash.

## Scientific scope and sources

[Gross et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) give a reference protocol with 25,000 plated cells, 24 h before treatment, replacement after 48 h of exposure, four fields and 30 min imaging through 96 h. These are W12 checks. The protocol does not specify all initial conditions, uptake rates or cell losses. No fitting is part of this work. Related experiments and the current evidence for each mechanism are listed in the [mechanism inventory](well-mechanisms.md#mechanism-inventory).
