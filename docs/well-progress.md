# Culture well implementation record

The [execution plan](flat-well-assay-plan.md#execution-order) owns the dependencies and acceptance checks. Record a check here only after collecting its result. Results from synthetic fixtures describe the model under those inputs. They do not establish cell-line parameters.

## Current state

W0 through W4 and W6 passed the single-device controls. W8 is active. The baseline revision is `0e6e704` on `feature/cell-shape`. The first experiment compares the same frozen plate before and after a physical medium exchange. A change in live count must reconcile against native events, a change in visible count against the observed lifetimes, and a change in each conserved inventory against actual field transfers. Keep unknown attachment state distinct from a measured zero.

Run the shared W8 controls. Then exercise W5, W7, W9, W10, W11 and repeat W12 with the integrated configuration. The separate [Python inventory](experiment-capabilities.md) defines workflow opportunities outside these work packages.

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

The [adhesive area experiment](https://pubmed.ncbi.nlm.nih.gov/9162012/) separated spreading from ligand density. [Klein et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2755619/) altered matrix rigidity and measured cyclin D1 and cell-cycle entry. They motivate independent interventions. The elastic model and reduced kinase are explicit synthetic hypotheses. Measuring area and traction at equal contact count would test the transfer.

### Results

| Check | Evidence |
| --- | --- |
| First failure | SYCL before implementation, `build/wells/w2before/m{120,400}`. Both 1,000 µm³ cells at 20 µm spacing entered S at minute 6 and divided at minute 18 for both footprints. The first fixture omitted a phase duration. Adding an explicit fixed S-phase clock permitted exit after the existing copying gate. |
| Geometry and contact | ARC 11812821, `build/wells/11812821/data/m{120,400}`. The wider disk reached 326.19 µm² at minute 2 and touched its neighbor. Kinase amounts first separated a minute later. Through minute 24, neither wide cell entered S. The narrow pair divided at minute 18. Removing contact inhibition restored both divisions. The analytic convolution for force and area matched within 4 × 10⁻⁶ relative at 1 and ¼ minute steps. At 32 µm spacing the stationary pair became neighbors after spreading across bins and moved apart. |
| Force and imaging | Replacing the kinase input with basal traction left contact and an independent reporter unchanged. The 20 kPa coated arm divided. At 0.1 kPa the force fell below 5,000 pN. No coating or zero stiffness gave zero force and kinase activation. None of these three divided. The first test omitted the separate contact sensor and could not observe counts. Fixed snapshot contact analysis to use the mechanical radius. Rescoring ID 0 at 1 and ½ µm per pixel gave 45 and 169 nuclear pixels and one contact each. |
| Tests | 61 host molecular tests at both precisions and 279 API/tool tests with 12 skipped. CUDA FP32 11812838 and FP64 11812839 passed 23 cases, including division, rounding, measured insertion, wash compaction, checkpoint and invalid input. SYCL CPU passed 15 + 8 cases in `build/wells/w2{reg,more}.log`. ARC 11812845 repeated 23 with image rescoring. |
| Integration and cost | [Plate driver](well-study.md#vary-contact-area-and-support-stiffness), ARC 11812829 vs 11812842. The 24 wells with unconnected force retained all W1 counts and peak residual 4.214 × 10⁻⁸ fmol. Native totals were 2.060 vs 1.989 s. With spreading disabled 8,721 W1 payloads were byte identical. Optional state adds two scalars per slot, 8 or 16 bytes. ARC 11812845 recorded host peaks of 218,804 vs 218,832 KiB. Peak device usage sampled at 50 ms across the pair was 409 MiB including runtime overhead. |
| Peer allocation | ARC 11812841 could not run the two-device checks because its allocated A40 pair lacked native peer atomics. A connected A100 check remains pending. Repeat with the combined W12 inputs. |

## W3 · Changing fill

The old SYCL engine left both amounts and volume unchanged at the two requested operations in `build/wells/w3before`. Move ownership of volume and the physical event cursor into the resident field. Verify the four independent tracer controls in the plan, then test cellular competition, exchange replay and the plate study. Neither medium concentration scaling nor a cell count can identify a volume transfer alone.

### Results

[An evaporation and compensation experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990580/) followed liquid losses and osmolality in small-scale culture. This motivates the independent sample and solvent-loss controls. No evaporation rate is inferred from that system.

| Check | Evidence |
| --- | --- |
| Fluid ownership | The [finite fill](settings-reference.md#physical-transfers-and-evaporation) applies withdrawal, evaporation and addition once per boundary. Nutrient, membrane, secretion, lysis, support overlap and oxidation calculations use current voxel capacity. Snapshots use a captured mesh. The changes are shared across all cells. Their inherited and intracellular quantities are unaffected by a pure fill operation. |
| Analytic branches | ARC 11812860 FP32 and 11812862 FP64. [One mL, two tracers](../examples/flat_well/liquid.yaml). Removing ¼ mL left 1,500 pmol at 2 µM, evaporation left 2,000 pmol at 8/3 µM, top-up left 2,000 pmol at 1.6 µM and exchange gave 4,000 pmol at 4 µM. Two cells saw the same first uptake and soluble amount as a half-depth well with matched starting concentration. No pool was diluted. |
| Failure and replay | ARC 11812852 failed on an unsupported nested CUDA lambda. The shared transfer now launches through a named kernel. In 11812858 the second periodic checkpoint overwrote the first at minute 4. The fixture now ends after minute 3 so restoring minute 2 consumes the refill exactly once and restoring minute 3 consumes none. The original and resumed fields matched exactly. |
| Integration | [Changing fill](well-study.md#verify-fluid-amounts-with-cells-present), 40 wells per precision in `build/wells/<job>/data/plate`. In the thinner well the mitogen concentration at dosing was 41.885 nM after sampling and evaporation vs 36.448 nM unaltered. Peak residuals for the 16 variable-fill cases were 3.135 × 10⁻⁸ and 3.47 × 10⁻¹⁷ fmol. The 8,804 pre-existing per-case control payloads matched W2. |
| Costs | The eight FP32 fill cases ran for 0.675 s native total and emitted 25.60 MB vs 0.669 s and 25.49 MB unchanged. ARC 11812901 measured 211,116 KiB peak RSS with fluid events vs 211,280 without, with 319 MiB sampled peak device usage including the runtime across the pair. No resident per-cell or per-voxel state was added. Storage scales with scheduled operations × fields. |
| Checks | 18 CUDA checks on both precisions and SYCL CPU, then ARC 11812902 and SYCL included the 19th test with 4 × 4 mesh, ¼ minute steps, µM conversion, conditional return and tampered receipt rejection. ARC 11812901 passed 27 earlier plate and metabolic cases. Host checks plus 281 Python checks passed with 12 skipped. Variable-fill gas exchange remains a W4 dependency. |

## W4 · Cell exposure through depth

ARC 11812902 (`build/wells/11812902/data/column-*`) reproduced the old mixed result. In a synthetic 2 mm column with D = 30,000 µm²/min and a 2 or 20 µm/min bottom sink, all positions read 0.941767 or 0.548976 mM after 60 min. This makes the cell surface and bulk indistinguishable. Use a separate chemical depth grid, a prescribed gas boundary and the same fixed cell volume and sink. Compare layer means and bottom exposure with the independent column solution and close the sum of uptake, top flux and remaining field. Verify growth or energy coupling, changing depth, mesh refinement and restart.

[Oxygen microsensor measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC6495700/) distinguish concentrations through the medium from exposure at a monolayer. The [column](well-study.md#compare-bottom-and-bulk-exposure) and [renewal study](../examples/flat_well/oxygen_study.py) use synthetic inputs. A direct oxygen profile and per-cell uptake at the same density and time are needed to quantify a specific line.

### Results

| Check | Evidence |
| --- | --- |
| W4.1 · Different transport and motion dimensions | A planar cell samples the lowest liquid layer. A settling cell follows its measured clearance, then samples the floor. The top boundary reports its own net amount by substrate. With no sink or top flux an initially uniform column stayed uniform. Nonzero gas, no diffusion, fast diffusion, independent dense solves, layer removal, refill and restart are exercised in [column tests](../tests/python/integration/test_column_run.py). |
| W4.2 · Numerical failure | ARC 11812913, 27 closed cases. At 12,000 steps FP32 drift reached 2.127 fmol in 20,000. ARC 11812944 isolated a zero-flux membrane creating 2.50 × 10⁻⁶ fmol with and without grouped solves. Commit `56a8617` keeps a zero transfer exact. ARC 11812952 reduced the worst residual to 0.737 fmol. A host prototype (`build/wells/precision.cpp`) isolated the rest in the vertical sweep. Keeping the rounded right-hand-side remainder in adjacent equations preserves balance without an additional field buffer. |
| W4.3 · Depth and time refinement | Final CUDA FP32 11812978, FP64 11812979. See `build/wells/<job>/data/columns/comparison.csv`. At 20 µm/min, 64 layers and 0.005 min steps the mean and bottom were 0.650020 and 0.443815 mM. Independent values were 0.651439 mean, 0.447248 first-layer average and 0.442654 at the support. At 32 layers the largest profile error fell from 0.01087 to 0.00607 mM between 0.1 and 0.005 min steps. At 64 layers and the finer time it was 0.00343 mM. Total residuals over 27 cases stayed below 0.00738 fmol FP32 and 2.19 × 10⁻¹¹ fmol FP64. The finite-layer approximation has visible spatial error. |
| W4.4 · Downstream control | The 16 integrated wells per precision crossed two or four starting cells, 100 or 200 µm depth, one or eight layers and 0 or 8 µm/min gas supply. At 200 µm with four cells and supply, first-minute oxidative ATP production was 2.784 vs 0.0482 fmol/min. The mixed and layered controls agreed at matched pre-uptake oxygen in the separate native test. Integrated peak oxygen residuals were 1.78 × 10⁻⁴ fmol FP32 and 2.85 × 10⁻¹³ FP64. Inspect `data/oxygen/comparison.csv` and each `oxygen.csv`. The examples measure direct uptake every diffusion step. |
| W4.5 · Regression and compatibility | 39 checks per precision on CUDA and 39 on SYCL CPU. ARC 11813011 passed 65 chemistry and synthesis cases. Host checks and 282 API/tool tests passed with 12 skipped. SYCL CPU repeated the refill at the restore boundary in `build/wells/w4refill.log`. 11812990 repeated W3 and the plate tests. All 40 count, phase and lineage files and 16 wash censuses matched. The numerical correction changed low-order amounts in the 40 cell and bath tables. Rerun older membrane studies to compare at a common revision. No configuration migration. |
| W4.6 · Cost | 27 native runs took 6.49 s total FP32 and 6.92 s FP64. A separate 600-step pair used 217,568 and 217,712 KiB host peak, 319 MiB sampled device peak across both and 67,064 and 78,452 output bytes for one and 64 layers. The field itself costs one scalar per field per voxel. The vertical sweep stores two doubles per field per layer, and the gas ledger one double per gas per XY column. No extra per-cell allocation. Short runs include startup variation. |
| W4.7 · Applicability | The grid stretches uniformly with the fill. It does not advect a parcel from a pipette or model shear. Surface equilibrium is prescribed. A gas species declared as both a legacy and surface source is rejected. The W5 experiment tests localized delivery. |

## W6 · Field capacity

ARC 11812986 ran the eight-field renewal pair input and rejected the same model with one inert field. ARC 11812992 built an isolated 32-field fixed-array alternative from the W4 sources. Compare it with field-sized secretion storage, keeping death columns independent. Run 1, 8, 9 and 32 fields, inert and active ninth fields, explicit death, reordered fields, replay and the compiled extension.

### Results

| Check | Evidence |
| --- | --- |
| Storage and cost | [Field capacity](settings-reference.md#field-capacity). ARC 11813035 original, 11813036 fixed 32-field prototype, 11813061 dynamic. With 4,096 cells, 8,192 reserved slots and 250 steps the model-sized layout ran in 0.039 to 0.040 s without snapshots at 1, 8, 9 and 32 fields. The fixed 32 alternative took 0.040 to 0.041 s. Both peaked at 321 MiB device usage sampled every 35 ms. At 32 fields peak host RSS was 216,672 vs 217,672 KiB. Snapshot runs emitted 3.44, 5.16, 5.41 and 11.07 MB. The speed difference is small compared to launch variation. |
| Choice | Fixed 32 inflated every FP32 captured row to 312 bytes and failed the 36-field case on 11813056. The new captured row is 184 bytes vs 216 originally. Each type uses 328 bytes plus 16 per field in FP32. Each mutable field adds 4 bytes per reserved slot. The old 8-scalar or proposed 32-scalar chemotaxis scratch array became one scalar. Each field costs 4 bytes per voxel plus solver coefficients and optional mechanisms. FP64 doubles scalar storage. |
| Production | [Ninth-field study](well-study.md#add-a-field-to-the-renewal-assay), 11813061 FP32 and 11813069 FP64. All original per-cell readouts and lineage logs matched the inert addition across both wells. The active vehicle retained 3.05555 fmol in cells by minute 240. Peak tracer residuals were 6.20 × 10⁻⁶ and 7.11 × 10⁻¹⁵ fmol. The eight-field inputs matched the 300 prior binary and non-timing CSV payloads. Nine fields matched all 300 corresponding prototype payloads. |
| Specific controls | [Native cases](../tests/python/integration/test_field_capacity.py) and the compiled glioblastoma model passed in both CUDA precisions and SYCL CPU. Tested a 36-field well, reordered two-type uptake, CSV overrides, both death rates, late secretion, callback-induced necrosis and exact replay. A separate ninth buffer component was rejected. Fixed initial membrane width when per-cell uptake adds an extra substrate profile. |
| Compatibility | ARC 11813105 and 11813131 restored prior-revision eight-field and custom rate checkpoints. Final cell and field payloads matched. Missing test tools, ambiguous pytest root and omitted rendering script interrupted different test bundles. ARC 11813067 passed 107 regression cases with one skip, one peer deselected and an absent repeated-run executable. Built the executable and Python extension in 11813085. ARC 11813163 then passed all 21 repeated-run, binding and capacity cases. ARC 11813119 passed 218 direct validation checks. Local checks passed with 282 API/tool cases and 12 skipped. |
| Follow-up | The direct oxygen uptake balance and the metabolite inventory are separate. The active renewal vehicle at 240 minutes also showed −0.000383 fmol in the FP32 residue balance. W8 must bound that discrepancy against FP64 before interpreting resource limitation. |

## W8 · Contact, finite nutrients and intercellular communication

Start with the existing density, neighborhood, finite ligand and refeeding cases. Confirm physical separation, contact count, local concentrations, metabolic and receptor activation, response, division and conservation. Identify a missing consumer before changing any equation. The transfer control must move measured soluble material from the donor exactly once, including accompanying nutrients, without its cells.

## Scientific scope and sources

[Gross et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) give a reference protocol with 25,000 plated cells, 24 h before treatment, replacement after 48 h of exposure, four fields and 30 min imaging through 96 h. These are W12 checks. The protocol does not specify all initial conditions, uptake rates or cell losses. No fitting is part of this work. Related experiments and the current evidence for each mechanism are listed in the [mechanism inventory](well-mechanisms.md#mechanism-inventory).
