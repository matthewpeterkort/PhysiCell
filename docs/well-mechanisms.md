# Can PhysiCell represent a realistic culture well?

The [execution plan](flat-well-assay-plan.md#execution-order) maps every audit ID to an implementation step, a matched control and a completion check.

**Yes for a defined subset of experiments.** A researcher can start with an established monolayer, change a fixed fraction of the medium, follow uptake and intracellular reactions, and compare division and death across generations. That is enough for useful experiments with a specified cell model. A realistic starting population, local exposure and cell response still need independent checks.

**Three missing distinctions matter most for adherent cultures.** The number plated can differ from the number retained. Spread area can change at fixed cell volume. Concentration at the cell surface can differ from the bulk concentration. All three can change what the experiment measures before a compound reaches its intracellular target.

Scope is static, adherent, mammalian monolayers, with [Gross et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) as a concrete example. Suspension, perfusion, spheroids and organoids need separate assessments. This review covers the local branch based on `9ca62d6`. It separates the general engine, the `WellStudy` runner and individual profiles. Ongoing polymerase changes are outside the historical results below. See the [Python inventory](experiment-capabilities.md) for experiment tooling.

## A practical boundary

- **Use the existing well now** for pulse versus continuous exposure, washout versus redosing, entry versus activation, reduced nutrient supply, or a specified checkpoint perturbation. Match the starting population and measure the intermediate as well as the endpoint.
- **Start from a measured state** when the question begins after attachment or when the free concentration at the cells is already known. This can remove the need to simulate how that state arose. A measured time course imposed on the model cannot also test whether the model predicts it.
- **Extend the engine** when the intervention changes a physical state that the model collapses into another one. A coating, a change of fluid depth and a change of compound need different tests. A poor growth curve alone cannot identify the missing state.

## Mechanism inventory

“Supported” means a configurable path exists. “Reduced” identifies a simplifying assumption. “Gap” identifies an intervention that needs new behavior for the stated distinction. “Open” concerns evidence or a specific model configuration. The checks in the last column are proposed unless a result is explicitly recorded.

| ID | Experimental distinction and input | Current state and what consumes it | Observable, control and disposition |
|---|---|---|---|
| P1 | Different starting distributions at the same plated count. Positions in µm, phase age in min, volumes in µm³ and pools in fmol | [Plating and founder tables](gross-inputs.md) and [founder sampling](../python/physicell/founders.py) initialize cells, phases and molecular state. | **Supported, inputs open.** Freeze rows by replicate. Compare phase, size, density and live count at dosing. A synthetic plate cannot establish the reporter line's starting distribution. |
| P2 | Same seeded count, different adhesion to the culture surface or retention after washing | [Plating](well-study.md#specify-the-cells-at-plating) places cells directly. Cell–cell springs do not track cell–plate binding. Changing the medium updates fields and retains resident cells. | **Gap.** Count attached, suspended and discarded cells before and after a sham exchange. Distinguish detachment from death and loss from the camera field. A measured retained population is sufficient for questions that start after the wash. |
| P3 | Same volume and spacing, different spread area or coating | [Pair forces](../src/simulation/cell/mechanics/contact/forces.h) use radii, adhesion and repulsion. Pressure, membrane contacts and optional [contact regulation](../examples/flat_well/profiles/components/density.yaml) can affect the cell. Projected nuclear coverage is an observation. | **Reduced mechanics, gap for independent spreading.** Compare footprint in µm², height, contact duration, entry into S and divisions per starting cell. Changing cell volume to force a larger footprint also changes concentrations. |
| P4 | Crowding versus a depleted growth signal | [Density controls](../examples/flat_well/density_study.py) and [neighborhood controls](../examples/flat_well/neighborhood.py) can vary spacing, repulsion, local uptake and lateral mesh. | **Supported, coupling open.** At fixed initial cells compare uptake enabled and disabled, then vary spacing at matched local mitogen. Record contacts, pressure, local concentration and downstream cycling. A [synthetic run](variation-results.md#local-exposure) showed local concentration differences. |
| B1 | Pulse, partial replacement, complete washout or fresh vehicle at fixed volume | [Study resolution](../python/physicell/study.py) creates timed recipes. [Field updates](../src/simulation/field/diffusion/advance.cpp) replace the same fraction in each voxel. Cell pools persist. | **Supported.** In a cell-free well check each solute against (1 − fraction) × old + fraction × fresh. Then check bath, cellular and discarded fmol with cells and restart across one exchange. [Integration checks](../tests/python/integration/test_intracellular_chemistry_run.py) cover receipts and replay. |
| B2 | Same nominal concentration after a top-up versus replacement, sampling without replacement, evaporation | Volumes in mL are alternatives between runs. Native evaporation rescales concentration for one field. The fluid volume, depth and capacity do not evolve together. | **Gap for changing fill.** Measure remaining volume and solute amount. A nonvolatile tracer should conserve amount under evaporation and lose the sampled fraction under aspiration. |
| B3 | Bulk versus bottom exposure at different depths or oxygen demand | The [well runner](../python/physicell/study.py) makes one vertical layer with lateral diffusion. Optional gas transfer uses depth, equilibrium concentration and transfer velocity. The core also supports [3D grids](user-guide.md#model-support). | **Reduced in wells.** Compare bottom and bulk oxygen by depth and density with uptake on and off. First try a 3D field with cells confined to the floor and an explicit top boundary. A general 3D grid alone does not establish that confinement or boundary flux. |
| B4 | Same volume and dose, different pipetting location, mixing, meniscus or wall exposure | The well uses a square of equal area. A scheduled exchange is spatially uniform. Lateral diffusion can evolve a gradient after it exists. | **Gap when delivery geometry matters.** Compare an inert tracer at center and edge versus time after a localized addition. Uniform replacement suffices if mixing is fast relative to uptake and sampling. |
| B5 | Same total dose, different unbound fraction, plastic sorption or degradation | [Field transport](settings-reference.md#microenvironment) includes diffusion and decay. The study rejects ordinary decay for inventoried compounds. [Reversible carriers](../python/physicell/biology.py) govern cell entry. There is no standard finite reservoir for protein-bound or plate-bound drug in the well. | **Conditional gap.** Compare free and total drug in cell-free medium, then add cells. Track recovery after washout. Use measured free exposure if available. Separate reversible binding from irreversible loss before adding either. |
| B6 | More extracellular species, several compounds or mixed cell types | The core supports multiple cell types and shared fields. The [native limit](../src/simulation/limits.h) is eight substrates. The example [renewal recipe](../examples/flat_well/profiles/components/renewal.yaml) lists six medium species alongside drug and mitogen in the combined example. | **Capacity limit.** Count the resolved fields first. A ninth independent signal needs additional capacity or a justified reduction. Mixing cell types also requires an explicit starting mixture and interaction model. |
| C1 | Substrate scarcity versus direct inhibition of growth | Optional [metabolism and synthesis](protein-study.md) connect nutrient uptake, ATP, maintenance, amino acids, protein renewal and growth. Buffer chemistry gives a pH signal. A profile must explicitly consume that signal for a biological response. | **Supported in part.** Check uptake and ATP against competing demands and biomass, then refeed. [Tests](../tests/python/integration/test_protein_synthesis_run.py) cover shared supply and daughter renewal. A declared nutrient field alone does not establish dependence. |
| C2 | Secreted factor versus direct cell contact | Secretion, diffusion, uptake, cell-type contact rules and [reaction regulators](../python/physicell/chemistry.py) provide distinct routes. | **Supported for chosen signals.** Switch off ligand release with contact unchanged, then block reception. Compare local concentration, intracellular response and fate. Verify replenishment and depletion for a finite source. |
| C3 | Entry, activation, clearance and target engagement | [Membrane transfer and reactions](../examples/flat_well/profiles/gemcitabine.yaml) connect parent, metabolites, target binding and DNA incorporation. [Controls](well-study.md#distinguish-drug-entry-from-activation) distinguish zero transport from zero activation. | **Supported for configured mechanisms.** Check free parent and active amount per cell plus whole-well balance. A new drug needs its own targets and consequences. A generic drug name supplies neither. |
| C4 | Slow cycling versus reversible withdrawal versus a durable arrest | Cell-cycle clocks, growth signals, licensing, molecular checkpoints, inhibitor production and [persistent regulation](../examples/flat_well/profiles/components/withdrawal-memory.yaml) are configurable. | **Reduced, attribution open.** Start viable cells in confirmed G1, withdraw and restore mitogen with adequate energy. Follow incorporation, S exit and descendants. [Synthetic controls](variation-results.md#damage-response) demonstrate release in selected settings. Lack of division by the imaging cutoff cannot establish senescence. |
| C5 | Failure to enter S versus stalled replication, incomplete repair or delayed mitosis | [Replication, checkpoints and recovery](multigeneration-assay.md) use finite pools, fork state, damage, repair and gates. A configured phase transition can control actual division. | **Supported, model-specific.** Follow first incorporation, remaining template, blocked forks, S exit, mitosis and division per eligible lifetime. Test withdrawal and recovery separately. New mechanisms such as spindle missegregation would need their own state if the experiment measures those outcomes. |
| C6 | Heterogeneous founders versus unequal inheritance versus variation after birth | [Variation controls](biological-variation.md) include founder sampling, partitioning, variable production and memory. | **Supported, inputs open.** Match initial distributions and compare sister differences at birth and later. Check mother-to-daughter material sums. A distribution of single-cell values alone cannot fix cross-generation correlations. |
| C7 | Fewer divisions versus more deaths versus physical loss | Standard apoptosis and necrosis, [intrinsic execution](settings-reference.md#intrinsic-apoptosis), removal and selected release paths exist. Other loss routes need independent evidence. | **Reduced.** Record commitment, onset, removal, discarded material and censoring separately. Compare native events per cell at dosing with division and death per eligible daughter. See P2 for exchange losses. |
| O1 | Simulated state versus what the experiment detects | [Sampled fields](sampled-observations.md), reporter channels, visibility, lifetime and sister analysis operate alongside native events. | **Supported proxies.** Rescore identical channels with a second threshold. Native event counts must remain fixed. Check field exits, failed detections and missing frames. A positive HDHB call cannot by itself establish DNA synthesis. |
| O2 | Reduced tile versus a full experiment | [Short scale and replay checks](variation-results.md#verification-and-limits) exercised 25,000 starting cells for 20 minutes. Reduced multigeneration runs used a different extent and time horizon. | **Full validation open.** Repeat with actual area, fill, fields, timing and replicate inputs. Refine the mesh, diffusion and phenotype clocks and chemistry substeps independently. Report resource balances, runtime, peak memory and output size. |

## What to check first

1. **Establish the untreated baseline (P1–P4, C1, C4, C6, O1).** At two starting densities, follow vehicle from plating through the first exchange and at least one daughter generation. Count cells immediately before and after exchange. Record live, dead, detached and out-of-field cells separately where measured. Then compare the time to first DNA synthesis, division and death. A loss at exchange and a change in later cycling require different explanations.
2. **Separate contact from supply (P3–P4, B3, C1–C2).** Cross density and fill depth with the same medium concentrations. Changing depth also changes total molecules per well. Add a control with matched local exposure or an independently measured bottom concentration. Compare pressure, footprint, oxygen, mitogen, ATP and division time. Keep input kinetics fixed. Stop at the simpler model if it resolves the distinction at the precision of the assay.
3. **Establish delivered exposure (B1–B5, C3).** Compare cell-free and populated wells through dose, refresh and washout. Check delivered, residual, discarded, internalized, converted and released amounts without double-counting products. Resolve a missing mass balance before assigning loss to uptake.
4. **Test the biological response and its observation separately (C3–C7, O1–O2).** Compare matched vehicle and exposure with the same starting plate. Score early and late death, daughter division and reporter calls separately. Check a second exposure schedule or density without changing the response model. Treat conditions already used to select mechanisms as retrospective checks.

### Evidence that would justify new physics

- **Attachment and footprint.** [Chen et al.](https://pubmed.ncbi.nlm.nih.gov/9162012/) experimentally varied spreading in endothelial cells. This motivates a test of independent area at fixed volume. It does not establish that this explains AU565 behavior.
- **Vertical transport.** [Metzen et al.](https://pubmed.ncbi.nlm.nih.gov/7624611/) measured different pericellular oxygen tensions in monolayers under shared culture conditions. Measure the bottom-to-bulk difference for the chosen line and fill before committing to a layered solver.
- **Drug loss.** [Plastic adsorption measurements](https://pubmed.ncbi.nlm.nih.gov/16905298/) varied by drug and container. Check the specific compound and medium before introducing a sorption model. The existing gemcitabine comparison does not identify plastic binding as a cause.

## Smallest implementation if a check fails

Only implement the row whose paired interventions the existing model cannot distinguish. Supply all rates, capacities, trigger thresholds and couplings through typed Python and direct YAML, with units and evidence. The following are design proposals.

| Dependency | Owner and proposed inputs | Transition, consumer and acceptance test |
|---|---|---|
| P2 | A per-cell plate attachment state in [population storage](../src/simulation/population/storage), initialized at seeding or insertion. Supply attached status, binding and release rates in 1/min, and wash retention fractions by state. | An exchange removes eligible cells once and records their IDs and cargo as discarded. Mechanics and imaging can distinguish suspended cells. Test identical chemistry with zero versus full removal of suspended cells. Retain attached IDs and reconcile cell and solute totals. |
| P3 after P2 if attachment history matters | A footprint state distinct from volume, with area in µm², relaxation time in min and an explicit response to contact or coating. Feed the measured geometry to [forces](../src/simulation/cell/mechanics/contact/forces.h), neighbor search and any chosen growth rule. | Test two areas at identical volume, mass and spacing. Verify contact changes without creating material or diluting intracellular pools. Changing only the rendering must leave fate unchanged. Add shape detail only for a measured distinction. |
| B2–B4 | A well fluid budget beside the [field schedule](../src/simulation/field/diffusion/advance.cpp) with volume in mL, area in µm² and added, removed and evaporated volumes. For gradients, first test the existing field solver with a top flux and a bottom cell layer. | Update all solute amounts and field capacities consistently. Feed the resulting concentration to transport. Separate bottom and bulk readings. Check zero uptake, a conserved tracer, fixed-volume equivalence and convergence under vertical refinement. Local dosing additionally needs a spatial delivery mask. |
| B5 | An optional extracellular reservoir with free and bound amounts in fmol, capacity in fmol and measured exchange rates. Distinguish mobile serum-bound material from material retained on the wall. | Share the free pool with uptake. Exchange removes mobile amounts and retains wall-bound amounts. Test a cell-free pulse and washout, zero binding, saturation and subsequent release. |

For any persistent state, define initialization, daughter inheritance or reset, relocation, type change, death, removal and reuse at the owning type. Save that state and the intervention cursor. Test a restart just before a transition, an invalid input, a disabled case and two settings on the same executable. Verify that the disabled path preserves existing behavior. The [timestep](../src/simulation/population/timestep.cpp) orders cell transport before intracellular chemistry, then due phenotype and mechanics updates. A changed state must reach its intended consumer at the specified time.

## Why the AU565 results leave several explanations open

The [published single-agent protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/) starts with 25,000 cells per well, changes medium and adds drug after 24 hours, and refreshes all arms after another 48 hours. Four locations were imaged every 30 minutes across 96 hours, with three biological replicates. Match the [released frames and exclusions](au565-gemcitabine-audit.md) and distinguish the runner's pre-exchange sample from the lab's first post-addition image.

- **Starting state can dominate before treatment.** In the historical [opening reserve controls](variation-results.md#opening-state-and-turnover), all 26 S-phase founders in a synthetic empty-reserve plate died before dosing. Changing the synthetic opening reserve prevented vehicle deaths. This flags initialization as a competing explanation for apparent drug effects.
- **The same count can hide different cell histories.** The [retrospective fit](variation-results.md#retrospective-fit) improved 10 nM count errors on two plates while worsening reporter fraction errors. Even ideal cell mechanics would not make a reporter classification equivalent to DNA synthesis.
- **A response at one dose did not transfer.** In [job 11811085](variation-results.md#native-timing-confirmation), the 64-founder timing profile overgrew in vehicle. From 10 to 30 nM, cumulative deaths per starting cell increased in the released tracks and decreased in the model. This result applies to that profile. It does not establish whether the cause is delivery, target engagement, recovery, inheritance or execution.

The most useful first comparison is a matched vehicle series at two densities, with a retained-cell census around exchange and a local exposure measurement. If those pass, examine daughter-cycle timing, target engagement and recovery at fixed inputs. Reserve mechanism-specific extensions for the first observed failure that existing inputs cannot separate.

## Reproduce the configuration checks

Run from the repository root in a Python environment with NumPy and PyYAML. This only resolves example inputs.

```sh
PYTHONPATH="python:examples/flat_well${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
from dataclasses import replace
from physicell.study import WellStudy
from protein_study import paired_study

study = WellStudy.from_yaml("examples/flat_well/study.yaml")
v = study.protocol.volumes_ml[0]
protocol = replace(study.protocol, volumes_ml=(v, 2*v), mesh_xy=(2, 2))
for case in replace(study, protocol=protocol).resolve():
    domain = case.model.settings["domain"]
    print(case.key, domain["use_2D"], domain["dz"])
try:
    replace(protocol, mixing="stratified")
except ValueError as error:
    print(error)
else:
    raise AssertionError("Recheck whether stratified wells are now supported")
for case in paired_study().resolve():
    fields = case.model.settings["microenvironment_setup"]["substrates"]
    print(case.key, len(fields), [field["name"] for field in fields])
PY
```

The two synthetic fills produced one layer of 100 and 200 µm respectively, each with vehicle and exposure. The protocol rejected stratified mixing. Both renewal cases used eight fields. These checks confirm the model configuration. No new biological comparison, parameter fit or native run was performed.

The Python assay, well study, sampled observation, Gross plating, protein study, variation and study configuration checks passed (82 tests). To rerun them in the project test environment use

```sh
python3 -m pytest -q tests/python/api/test_{assay,well_study,sampled_observations}.py \
  tests/python/tools/test_{gross_plating,protein_study,variation,study_config}.py
```
