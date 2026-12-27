# PhysiCell configuration reference

YAML and typed `physicell` constructors use the same public keys. Start with the [paired Python and YAML example](python-and-yaml-example.md) for a complete model. This reference covers common settings and the runtime constraints that matter when combining them.

## Find a field in the schema

The FlatBuffers schemas define the exhaustive fields, types, allowed values and units. Start at the `Model` table to find the record for a top-level key.

| Configuration area | Schema |
| --- | --- |
| Top-level model and finite Voronoi sheet | [model.fbs](../src/schema/model.fbs) |
| Domain, clocks, output, substrates, boundary and medium schedules, rules, parameters | [run.fbs](../src/schema/run.fbs) |
| Cell types and profiles, cycle, death, volume, mechanics, motility, interactions, custom data | [cell.fbs](../src/schema/cell.fbs) |
| Initial cells, lattices, insertions, plates and Python study records | [plate.fbs](../src/schema/plate.fbs) |
| Nutrient uptake, membrane exchange, hypoxia, metabolic reactions and growth | [metabolism.fbs](../src/schema/metabolism.fbs) |
| Intracellular species, reactions, chromatin, apoptosis and mitosis | [chemistry.fbs](../src/schema/chemistry.fbs) |
| Protein synthesis, replication and shared reaction regulators | [expression.fbs](../src/schema/expression.fbs), [replication.fbs](../src/schema/replication.fbs), [regulation.fbs](../src/schema/regulation.fbs) |
| Well fluid, extracellular chemistry, buffering, matrix, plate surface and attachment | [well.fbs](../src/schema/well.fbs) |

Read schema annotations when translating a record to YAML or Python.

- `map_key` turns a vector of records into an ordered mapping keyed by that field. If `map_value` is present, the value is that field alone. For example, `mechanics.affinities` maps a cell type directly to a number, while `substrates` maps an identifier to a substrate record.
- `inline_fields` places a nested table's fields at the enclosing level. Put `motility` directly under a cell or profile.
- `mandatory` marks required input. `allowed` lists accepted strings. Fields with the same `choice_group` are alternatives. For example, each `parameters.<id>` record selects one of `integer`, `number`, `flag` or `text`, with optional `units`.
- `authoring_default` describes the value used on omission where documented. `preserve_empty` distinguishes an explicit empty value from omission. Look for `inheritance` and `empty_clears` where the distinction affects inherited settings.
- `identifier` declares a name and `reference` points to that family. `selector_targets` ties a rule selector to its target field.

## Identifiers, units and order

Use lowercase snake_case identifiers such as `cd8_t_cell` and `ifn_gamma` in references, external CSVs and snapshot lookups. An optional `label` supplies display text. Preserve mapping declaration order and use sequences for ordered programs, events and repeated updates.

Use block mappings and lists in example YAML, with short numeric vectors on one line. Omit defaults unless omission would change inheritance. Use typed constructors in Python. Unit strings are case sensitive and unit labels alone do not rescale values.

## Convert an XML model

Import supported upstream PhysiCell settings, then validate the resulting model.

```sh
python3 tools/models/convert_model_xml.py path/to/PhysiCell_settings.xml path/to/model.yaml
./project_gpu --validate path/to/model.yaml
```

Keep referenced CSV and field files available. Update identifiers in input CSVs when XML conversion changes their spelling. The converter resolves relative inputs from the XML file's directory and writes absolute paths to YAML. Pass `--input-root` when the XML lists paths relative to a different directory, such as the root of a project with XML under `config`.

## Domain, clock and output

Supply increasing bounds on each active axis and a positive voxel spacing. A domain with `z` bounds is three-dimensional. For planar models, omit `z` and supply `thickness`. The engine uses one layer centered at zero and projects position, motion and division onto XY.

Planar division draws a unit vector in XY. Before any wall constraints or subsequent motion, the new daughter moves one mechanical radius along it and the parent moves half a radius the other way. Earlier versions projected this vector a second time against the in-plane cell orientation. That could leave the centers nearly coincident. Planar trajectories can change from the first division, including after resuming an older checkpoint.

```yaml
domain:
  x: [-500, 500]
  y: [-500, 500]
  spacing: 20
  thickness: 20
```

| Setting | Behavior and default |
| --- | --- |
| `overall.max_time` | Nonnegative duration, default 64,800 time units. The loop can start a step at the limit. Read the resulting time in `run.json`. |
| `overall.{dt_diffusion,dt_mechanics,dt_phenotype}` | Positive step lengths. Defaults are 0.01, 0.1 and 6. |
| `overall.{time_units,space_units}` | Unit labels default to `min` and `micron`. Specialist mechanisms can require these units. |
| `options.{seed,clock_seed}` | Seed is an unsigned 32-bit integer and defaults to zero. Set `clock_seed: true` to seed from the clock. |
| `options.{virtual_wall_at_domain_edge,automated_spring_adhesions}` | The virtual wall defaults off. Automatic attachment and detachment default on. |
| `save.folder` | Defaults to `output`. Override with `--run-dir`. |
| `save.full_data.{enabled,interval}` | Snapshots default off, with a 60-unit interval if enabled. An enabled run writes initial, scheduled and final frames. Override with `--snapshots on`. |
| `save.full_data.flux_columns` | Select flux columns to save. An explicit empty list writes well totals only. |
| `track_lineage`, `track_medium` | Enable lineage events and medium tracking, respectively. |

## Microenvironment

| Setting | Behavior and default |
| --- | --- |
| `substrates.<id>.{units,initial_condition}` | The key identifies the field in cells and rules. Declaration order determines storage order. Units default to `dimensionless` and concentration to zero. |
| `substrates.<id>.{diffusion_coefficient,decay_rate}` | Both default to zero. Diffusion uses length squared per time and decay uses inverse time. |
| `substrates.<id>.boundary.{enabled,value}` | General fixed boundary. Defaults to disabled with value zero. The engine reapplies active fixed values after cell exchange. Disabled faces use no flux. |
| `substrates.<id>.faces` | Overrides individual faces. In a planar domain only XY faces affect the field. Omitted face values inherit the general boundary value. |
| `field_options.initial_condition` | Set `enabled`, `type` and `filename` to import a CSV or MATLAB v4 field. CSV substrates without a column use their configured initial concentrations. |
| `field_options.track_internalized_substrates` | Tracks net per-cell exchange, splits amounts on division, and transfers amounts on ingestion and fusion. The stock molecular defaults release zero on removal. |
| `boundary_schedule[]` | Updates the concentration of a named substrate on a fixed face during the run. |

### Assay medium schedule

Each `medium_schedule[]` event names a substrate and a nonnegative `time` on the diffusion grid through `max_time`. For a fraction `f`, the default `replace` action sets every voxel to `(1 - f) × C + f × C_fresh`. Supply the fresh concentration with `concentration`, which defaults to zero. The `evaporate` action accepts `0 ≤ f < 1` and uses `C / (1 - f)`. Omit `concentration` for evaporation. Each substrate can have at most one event per step. The checkpoint saves the schedule cursor.

Use these events for uniform concentration changes. Use the [well fluid schema](../src/schema/well.fbs) for modeled liquid volume, flow and plate washes.

### Extracellular buffer readout

`buffer_model` uses an explicit `acid_field`, `initial_ph` in [0, 14], positive `water_p_kw` and one to eight named components. Each component needs a `pka` in (0, 14]. Use `closed` with positive `total_mm` or `open_co2` with positive `co2_mm`. Leave the other concentration at zero.

The equilibrium solver balances acid equivalents against changes in buffer base and water dissociation relative to `initial_ph`. The acid field supplies the equivalents directly. Snapshots expose `extracellular_ph` and rules can read `extracellular pH` on an enabled model. New, inserted and type-changed cells start at `initial_ph`. After transport, zero marks dead or out-of-domain cells.

`buffer_model.share_voxel_response: true` evaluates the same equilibrium once per occupied voxel and assigns it to eligible cells. It defaults off.

## Cell definitions

Declare concrete types under `cells.<id>`. Numeric `id` defaults to the zero-based declaration index. `parent` names an earlier type. A root cell starts from the engine prototype.

Use `cell_profiles.<id>` for reusable trait blocks and select one with `profile`. A local block replaces the corresponding profile block. Native preparation applies the resulting blocks to the biological parent. Classical fields usually update individually. Specialist blocks such as `metabolism`, `intracellular_chemistry` and `protein_synthesis` replace the inherited mechanism. Distributions are local initialization inputs and can come from a profile.

Author sparse relationships by naming changed targets. An explicit zero overrides an inherited nonzero rate. Omit a map to retain incoming values. An empty `attack: {}` clears all attack rates, while empty affinities reset all values to one. A disabled flag can turn off an inherited enabled feature.

| Cell or profile key | Behavior |
| --- | --- |
| `cycle` | Select a model with `model`, then set optional `transitions` or `durations`. Durations apply after rates when both are set. `live_apoptotic` and `total_cells` use the live model with a diagnostic. `asymmetric_division.probabilities` maps daughter types to probabilities. |
| `death` | Ordered entries configure apoptosis and necrosis, including rates, phase timing and volume changes. Each update to an existing model preserves its unspecified parameters. |
| `volume` | Sets initial total and nuclear volumes, fractions, live-cell volume rates and relative rupture threshold. Geometry follows volume. |
| `mechanics` | Sets pair forces, adhesion range, affinities and automatic springs. With both equilibrium options enabled, absolute distance applies after relative distance. |
| `motility` | Sets speed, persistence and bias. `planar` restricts active migration to XY in 3D. Use `chemotaxis` for one substrate and `advanced_chemotaxis.sensitivities` for signed weights on several substrates. |
| `secretion.<substrate>` | Supplies `rate`, saturation `target`, `uptake` and `export_rate` for ordinary exchange. |
| `interactions`, `transformations`, `integrity` | Set target-specific interaction and transformation rates, attack duration and damage, and intrinsic damage and repair. General dead-cell phagocytosis supplies defaults for apoptosis and necrosis. |
| `custom_data.<id>` | Supply a numeric scalar or vector with a common layout across cell types. `conserved: true` splits the quantity on division. Units default to `dimensionless`. |
| `plate_attachment`, `spreading`, `matrix_response` | Set per-type substrate attachment, spreading and contact guidance. See the [well schema](../src/schema/well.fbs) for coefficients, units and initial traction alternatives. |

In YAML, `sample: 1.0` under `custom_data` is a dimensionless scalar. Use a block with `value` and `units` to specify a unit. The typed Python form is `pc.CustomDatum(value=1.0)`.

When comparing older SYCL runs, check models that use chemotaxis or substrate gradients. Some Intel GPU builds returned zero for interior X gradients on a linear field. Gradient sampling now indexes both neighboring voxels from the start of the substrate field. SYCL builds also preserve division when converting position ticks to coordinates. These fixes can change trajectories without a change to the input.

## Division on a plate

Choose `spreading.division` for each cell type. The mechanical radius `R` comes from the parent's footprint just before division. The direction draw is the same for all three policies.

| Policy | Area and traction | Placement along the division axis |
| --- | --- | --- |
| `round` | Round each cell and clear traction. | Move the parent by −R/2 and the daughter by R. |
| `split` | Halve the area and traction. | Move the parent by −R/2 and the daughter by R. |
| `bisect` | Halve the area and traction. | Place attached cells at the two semicircle centroids, −4R/(3π) and 4R/(3π). |

The height limits and detachment policy still apply. With `bisect`, both centers stay inside the original disk and their midpoint stays at the original center when the well permits both moves. Cells that are detached or released at division use the placement for `split`. The two footprints remain circular and may overlap. Subsequent mechanics resolves forces between cells.

## Basal fiber turnover

Use `spreading.traction.turnover` to let an attached cell assemble or disassemble contractile fibers without changing cell type, cycle phase or migration heading. Omit the block for continuous recruitment. The following example spends one quarter of the time assembled at steady state.

```yaml
turnover:
  assembly_per_min: 0.005
  disassembly_per_min: 0.015
  initially_assembled: false
  resting_fraction: 0.1
```

Both rates must be nonnegative with a positive finite sum. The cell uses the fiber state at the start of each diffusion step. An assembled cell uses the full traction target. Otherwise `resting_fraction`, between zero and one, scales the target after strain regulation and coating coverage. Current load relaxes toward it over `traction.relaxation_min`. An equilibrium start includes this factor. A specified initial load or per-cell measurement takes precedence.

For rates `a` and `b` and step `dt` in minutes, an unassembled cell ends assembled with probability `a / (a + b) × (1 − exp(−(a + b) × dt))`. Exchange the rates for the reverse transition. The endpoint probability accounts for repeated switches within the step. Load integration holds the starting state fixed, so use a short step relative to the turnover and relaxation times.

Attached cells start with their type's `initially_assembled` setting and reset it on type change. Split footprints inherit the state. Rounding at division, release and death clear it. Reattached cells start unassembled. When any type uses turnover, `plate_fibers_assembled` records the state as zero or one. A type without turnover reports zero and keeps its full traction target.

## Finite Voronoi sheets

For a planar sheet, `finite_voronoi` uses a bounded Voronoi cell to measure area, perimeter, contacts and exposed edge length. The plate tracks a separate basal footprint and traction load. See the [sheet parameters](../src/schema/model.fbs) and the [MDCK island inputs](../examples/epithelial_mechanics/mdck_islands/islands.yaml).

Set `nuclear_repulsion_pn` to a positive force scale to resist close approaches between cell centers. Each nucleus occupies a disk with the radius of a sphere of the same nuclear volume, capped at `radius_um`. For center separation `d` smaller than the sum `L` of two positive radii, the centers repel each other with magnitude `nuclear_repulsion_pn × (1 − d/L)²`. The force vanishes at and beyond contact. Use distinct initial centers. This soft force allows overlap.

The engine recomputes the radii as nuclear volumes change. Snapshots record the net force on each cell in `sheet_nuclear_repulsion_pN` separately from `sheet_elastic_force_pN`. The substrate reaction already includes its contribution. Omitting the setting or setting it to zero disables the force and its output column.

Use `free_edge_tension` for the extra line tension along exposed membrane, including the edges of gaps within the sheet. The [active finite Voronoi model](https://pmc.ncbi.nlm.nih.gov/articles/PMC10843280/) assigns an energy cost to this length. Specify a nonnegative `tension_pn` and a positive `junction_force_limit_pn`. Omitting the block or setting the tension to zero disables this contribution.

Each end of a shared edge where two free arcs meet contributes an attraction along the line between centers. At separation `d` below twice the clipping radius `R`, the force per exposed end is `tension_pn / sqrt(1 − (d / (2R))²)`, capped at `junction_force_limit_pn`. The cap bounds the force as a contact forms. A third cell covering that end removes its contribution. The force acts equally and oppositely on the pair and contributes to `sheet_elastic_force_pN`. It uses no basal traction budget.

When rerunning an older sheet, cells whose centers lie on or very near the same circle can change neighbors. The engine now checks ambiguous Voronoi corners using the stored position ticks. A shared point has zero contact length. This can change subsequent forces and motion.

An optional `crowding_tension` adds an area-dependent tension to `area_tension_pn_per_um`. For Voronoi area `A` in µm², the increment in pN/µm is `maximum_pn_per_um / (1 + (A / half_area_um2)^area_hill)`. The maximum is nonnegative. The half-area and Hill exponent must be positive. Omitting this block disables the crowding contribution.

The `active_area_tension_pn_per_um` rule adds a cell-specific contractile stress to the constant and crowding terms. It requires `finite_voronoi`, starts at zero and has a nonnegative limit in pN/µm. At each mechanics step, the latest rule value multiplies the derivative of projected area with respect to center position. Two clipped circular cells with contact length `L` feel an additional attraction of `(τ₁ + τ₂) L / 2`, where each `τ` is that cell's active area tension. This leaves the perimeter law and basal traction target unchanged. Snapshots include `sheet_active_area_tension_pN_per_um` when configured.

The `cortical_tension_pn` rule adds a nonnegative line tension to the perimeter of each responding cell. The baseline is zero. At each mechanics step, a cell with perimeter `P` and preferred perimeter `P₀` contributes `perimeter_modulus_pn_per_um × (P − P₀) + cortical_tension_pn` in pN. Each side of a contact contributes its own perimeter derivative. The two centers feel equal and opposite forces, even when only one cell responds. The rule requires `finite_voronoi` and uses the latest phenotype update. It leaves the basal traction target unchanged. Models with the rule report `sheet_cortical_tension_pN` and include its effect in `sheet_elastic_force_pN`.

With `basal_fibers`, the edge receives a share of the recruited traction load multiplied by `edge_propulsion_fraction`. By default that share is the exposed fraction of the perimeter. Two optional positive values modify the allocation.

| Field in `finite_voronoi.basal_fibers` | Effect |
| --- | --- |
| `edge_band_um` | Replace the perimeter fraction with the band width times exposed edge length divided by basal footprint area, capped at one. |
| `edge_force_limit_pn_per_um` | Cap the allocated force at this value times the exposed length. The remaining load is available for crawling and paired pulls. |

Use `sheet_edge_load_pN` for the allocated magnitude and `sheet_edge_drive_pN` for the net vector. Forces on opposite parts of a curved edge can cancel. The `sheet_crawl_force_pN`, `sheet_aligned_load_pN` and `sheet_isotropic_load_pN` columns describe the remaining allocation.

The `fiber_alignment_fraction` rule transfers part of the isotropic load to the aligned pair. It requires `basal_fibers` and `spreading.traction`. Its baseline is zero and its limit lies in [0, 1]. Each allocation first uses `aligned_fraction` and area recruitment to split the paired load. A rule value of 0.5 then moves half of the isotropic share to the aligned pair. This preserves the total paired load, edge drive and crawling force. Snapshots include `sheet_fiber_alignment_fraction` when the rule is present.

The aligned load represents two equal, opposed pulls. To let local cell shape guide their direction, set `basal_fibers.shape_guidance` with positive `half_area_um2` and `area_hill`. This adds the two-component unit vector `sheet_fiber_axis` to snapshots. Either sign denotes the same axis. The vector is zero when the aligned load is zero. Paired pulls leave the net force, crawling direction and cell trajectory unchanged.

At each save, the engine averages the doubled tangent angle along each Voronoi boundary as a vector. A round cell has zero directional preference. It averages these vectors and cell areas within twice the Voronoi radius using the same distance weights as anchorage. For mean area `A`, the weight of the shape vector is `1 / (1 + (half_area_um2 / A)^area_hill)`. The remaining weight goes to the doubled motility angle.

The optional nonnegative `shape_guidance.edge_weight` biases the axis along the free edge. Each cell contributes the integral of its exposed outward normal divided by its perimeter. The engine averages these vectors with the same weights. It adds the doubled angle of the local tangent with a weight equal to `edge_weight` times the length of the averaged normal. The default is zero. Half the angle of the combined vector gives the fiber axis. An indeterminate direction falls back to the motility axis.

Set `basal_fibers.traction_sites` to save the locations and forces of the paired pulls. Supply an integer `isotropic_pairs` of at least two and a `reach_fraction` in (0, 1]. Each pair extends equally in both directions up to the nearer Voronoi boundary or the cell's limiting radius. The fraction scales this distance. A coating disk with zero exterior ligand clips the resulting segment to the coated region.

Each row of `sheet_pole_offsets_um` and `sheet_pole_forces_pN` has four values per pair, ordered by endpoint as `[x₁, y₁, x₂, y₂]`. Add the offsets to the cell center to locate the endpoints. The first pair follows the guided axis or, without guidance, the motility direction. The remaining pairs divide the isotropic load equally among directions spaced by π / `isotropic_pairs` starting at the x-axis. The two pulls point toward each other and each carries half the pair's load. A pair with no load or no coated length has zero offsets and forces.

To reconstruct substrate traction, include the center force `sheet_substrate_reaction_pN` once and add the endpoint forces at their own locations. The center force already accounts for crawling and edge drive. The paired pulls contribute zero net force and torque but can carry a nonzero contractile moment. Omitting `traction_sites` removes the two columns without changing motion.

Use `neighbor_alignment` to turn motile cells toward one another. Set a positive `radius_um` and a nonnegative `rate_per_min`. Each living, mobile, attached neighbor strictly inside that radius contributes `rate_per_min * sin(θ_neighbor - θ_cell)` radians per minute. The sum uses the headings at the beginning of the mechanics step. A cell with zero motility contributes no direction. Omit the block or set its rate to zero to disable this interaction.

The turn preserves speed and precedes any stochastic redraw. The [neighbor alignment model](https://arxiv.org/abs/2102.09036) uses continuous angular noise. PhysiCell retains its persistence and redraw rules.

Use `velocity_alignment_per_min` for feedback from the last completed mechanics step. It turns a living, mobile, attached cell toward its own `sheet_step_velocity_um_min`, including the effects of contact drag. With rate `J` and signed angle `δ` from heading to velocity, the turn rate is `J sin(δ)`. For a fixed velocity, `tan(δ / 2)` decays by a factor of `exp(−J dt)` per step. This uses the deterministic part of [Giavazzi et al., Eq. 3](https://arxiv.org/abs/1706.01113). A zero velocity, zero heading or exactly parallel or opposite directions produce no turn.

This feedback follows neighbor alignment and precedes edge alignment. It preserves speed, and a stochastic redraw can replace the heading. The separate `alignment_per_min` acts after a redraw and uses the current provisional velocity before drag. Omit `velocity_alignment_per_min` or set it to zero to disable feedback from the previous step.

Set `edge_alignment_per_min` to a positive rate to guide crawling along the free edge in either direction. Omit it or use zero to disable the turn. A living, mobile, attached cell senses the mean exposed normal of itself and nearby cells, with the same perimeter normalization and distance weights as fiber guidance. After neighbor alignment and before any redraw, the component of the heading across the edge is multiplied by `exp(-rate * dt * length_of_mean_normal)`. The engine restores the original speed. An exactly normal heading has no preferred turning direction and stays unchanged.

To run one named island, append its record name to the YAML path. Both readers resolve cell CSVs relative to the YAML file.

```sh
./project_gpu examples/epithelial_mechanics/mdck_islands/islands.yaml#cn03_05 --snapshots on --run-dir output/cn03_05
```

For comparison with images, select the numbered snapshots at the acquisition times. The simulator includes the step at time zero and can advance one diffusion step beyond the last scheduled image before writing `final.json`.

## Metabolism

Use `min` for time, `micron` for distance and `mM` or `uM` for concentration in this mechanism. Coefficients and yields are model inputs. The [metabolism example](../examples/metabolism/README.md) shows how to configure the fields.

### Saturable uptake

In `metabolism.uptake.<substrate>`, supply positive `max_rate` in fmol/cell/min and `half_saturation` in the field's concentration units. A dissolved concentration field is required. For local concentration `C`, the request is `max_rate × C / (half_saturation + C)`. Where cells compete for limited voxel supply, requests are scaled by a common fraction.

Ordinary exchange runs first. Metabolic release follows uptake, then fixed faces replenish the medium. Keep linear uptake at zero for the same cell type and substrate, including CSV, distribution and rule overrides. Snapshot column `metabolic_uptake_<substrate>` reports the realized rate in fmol/min.

An omitted `metabolism` block inherits the parent mechanism. A replacement with `uptake: []` clears inherited uptake and glycolysis. In Python, use `pc.Metabolism(uptake=[])`.

### Reversible membrane exchange

Add `metabolism.membrane.<substrate>` with `kin` and `kout` in µm/min and an optional nonnegative `initial_concentration` in mM. With cell volume `V` in µm³, the signed membrane rate in fmol/min is `1e-3 × V^(2/3) × (kin × C_out - kout × C_in)`. Concentrations in this expression are in mM.

For fields in µM, the engine converts the bath concentration and the uptake curve's `half_saturation` to mM for membrane exchange and intracellular consumption. The `intracellular_concentration` signal is always in mM. Older runs that treated micromolar field values as millimolar at the membrane will change. Review any manually rescaled input coefficients before rerunning them.

Ordinary exchange requires positive coefficients and a matching uptake curve for intracellular consumption. `transport_only: true` allows zero coefficients and requires the substrate to be absent from metabolic and linear uptake. The implicit exchange balances the extracellular supply with intracellular amount and consumption. Division splits pool amount with volume. Type changes retain existing pool contents.

`lysis_release_fraction` and `ingestion_transfer_fraction` are in [0, 1] and default to zero. Lysis releases once, on exchange after lysis-phase entry or before removal if no lysis phase occurred. Ingestion uses the ingesting type's configured fraction. These fractions apply to the membrane pool.

Snapshot columns `metabolic_uptake_<substrate>`, `metabolic_consumption_<substrate>` and `intracellular_<substrate>` report signed net exchange, realized consumption and pool concentration. Release driven by a membrane substrate uses consumption.

### Cell-volume support exchange (`support_footprint`)

`metabolism.support_footprint: true` distributes uptake and membrane exchange over a cell-sized cube using overlap weights. It defaults off. All cell types must enable it and the run must use a single CUDA device. Release, secretion, oxidation and carbon-entry still use their usual per-voxel paths.

`metabolism.share_voxel_response` is a separate opt-in that shares a per-voxel membrane solve for cells with identical type, volume, hypoxia memory and available membrane pool. Choose at most one of these metabolism options.

### Glucose-dependent lactate release

In `metabolism.glycolysis`, name distinct `glucose` and `lactate` fields and configure uptake for the source. Supply `lactate_per_glucose` in [0, 2] fmol lactate per fmol glucose. Release scales with actual source uptake or intracellular consumption.

For a hypoxia response, set `adaptation` with a separate oxygen field, a threshold in field units and positive induction and recovery times in minutes. Optional `initial` is a memory in [0, 1]. Memory rises below threshold and decays otherwise. Each exchange uses the starting memory to interpolate toward `hypoxic_lactate_per_glucose` and scale uptake toward `uptake.<substrate>.hypoxic_uptake_factor`. An omitted hypoxic yield uses the baseline and the uptake factor defaults to one.

### Glycolytic acid-equivalent release

Supply `glycolysis.acid` and positive `acid_per_lactate` together to release acid equivalents. The field must differ from glucose and lactate. Acid release equals realized lactate release times this coefficient. Only one release pathway may write the acid product for a given cell type.

### ATP production-rate accounting

`metabolism.atp` requires an oxygen uptake field and a distinct lactate release field. Supply the coefficients explicitly. The linked and leak fractions are each in [0, 1] and sum to at most one. Oxidative ATP production is `p_to_o2 × (linked oxygen + leak_weight × leak oxygen)`. Glycolytic production is `glycolytic_atp_per_lactate × lactate release`.

Snapshots report `atp_oxidative`, `atp_glycolytic`, `atp_total` and the linked, leaked and unassigned oxygen rates in fmol/min. Rules can read ATP production rates when this block is configured.

### Biosynthesis and growth-coupled demand

In `metabolism.biosynthesis`, supply `stoichiometry` in fmol substrate per fmol biomass, `maintenance` in fmol substrate/cell/min and `requested_biomass_rate` in fmol biomass/cell/min. Use distinct uptake substrates within each list. Stoichiometric coefficients are positive and rates are nonnegative.

Allocation pays maintenance from realized uptake or intracellular consumption. If any maintenance demand is unmet, production is zero. Otherwise the least-supplied precursor limits production up to the requested rate. Unallocated supply creates no additional field sink. Snapshots expose `biomass_produced`, `biomass_maintenance_satisfied` and `biomass_maintenance_shortfall`.

### Biomass-to-volume growth

A positive `metabolism.biosynthesis.volume_per_biomass_fmol` in µm³/fmol adds volume each phenotype step from the realized biomass rate. Growth preserves the fluid fraction and puts the solid increment in the cytoplasm.

### Biomass-production cycle-entry gate

Use `growth.nutrient`, `growth.crowding` and `growth.biomass` to multiply the first live-phase exit rate by supply, pressure and biomass response factors. Crowding decreases the factor, while biomass increases it and requires `metabolism.biosynthesis`. The gate requires a single stochastic exit from the first live phase and conflicts with a cycle-entry rule.

### Reversible lactate exchange and oxidation

Combine a lactate uptake curve and a lactate membrane entry for reversible exchange. A conversion fed by lactate uses intracellular consumption. Glycolytic lactate release is a separate export flux.

### Oxygen-coupled oxidation

`metabolism.oxidation` requires uptake and membrane exchange for the substrate and distinct oxygen and product fields. Supply positive `oxygen_per_substrate` and nonnegative `product_per_substrate`. The membrane becomes storage-only for this substrate. After exchange, oxidation consumes intracellular substrate and extracellular oxygen, limited by their supply and the uptake curve. The result contributes to substrate consumption and product release columns.

### Conserved carbon-entry network

In `metabolism.carbon_entry`, each named substrate needs uptake, membrane exchange and a positive integer `carbon_atoms`. Reactions declare unique names, nonempty input and output lists, positive coefficients and nonnegative `requested_rate` in fmol/cell/min. Use each substrate once per side and keep the input and output substrates distinct. The reaction must close its carbon budget within a relative tolerance of `1e-9`.

Each reaction uses available intracellular input pools and runs in declaration order after membrane exchange. Products enter those pools before oxygen-coupled oxidation.

### Substrate conversions

Each `metabolism.conversions[]` entry names a substrate with uptake and a product field. Set nonnegative `yield_per_uptake` in fmol product per fmol of realized source uptake or consumption. Optional `hypoxic_yield_per_uptake` interpolates with adaptation memory and requires an oxygen field distinct from the source and product. Each cell type can have only one release pathway per product. Snapshots report `metabolic_release_<product>` in fmol/min.

## Initial cells

Use `initial.cells` for irregular positions or imported measurements. Supply three coordinates in µm and either a canonical `cell_type` per row or a shared default.

```yaml
initial:
  defaults:
    cell_type: migrating_cell
  cells:
    - position_um: [-8, 0, 0]
    - position_um: [8, 0, 0]
```

Use `initial.lattice` for regular geometry, `initial.filename` for a position CSV, or `initial.random_per_type` for random placement. A random count defaults to zero. Detailed position CSVs accept per-cell measurements and behavior overrides. See the [lattice guide](user-guide.md#place-cells-on-a-lattice) and [example CSV](../examples/tumor_immune/cells.csv).

Each `distributions[]` entry on a cell or profile selects a typed behavior. Use `min` and `max` for uniform laws, or `mu` and positive `sigma` for normal and log-normal laws. Sampling can use truncation bounds with an open interval. `enabled` and `check_base` default to true.

Use [scheduled insertion](user-guide.md#schedule-cell-insertion) to add cells during a run. Each event supplies `time` and a CSV path in `positions`, inline `cells` or a `lattice`.

### Individual attack and recognition settings

Use canonical target names in detailed CSV headers or distribution behaviors. Values must be finite, nonnegative and fit the selected precision.

| Behavior | Set on | Effect |
| --- | --- | --- |
| `attack tumor` | Attacker | Rate per minute of starting an attack against a nearby live tumor cell. |
| `immunogenicity to cd8` | Target | Multiplier on the initiation rate of `cd8` attacks. Zero prevents initiation. |
| `attack damage rate` | Attacker | Damage delivered per attack minute. The separate `damage rate` describes intrinsic accumulation. |
| `attack duration` | Attacker | Mean duration in minutes. A duration of zero gives one mechanics step per engagement. |

Blank or `skip` CSV entries leave values unchanged. Distributions apply after CSV overrides in declaration order. A rule replaces its target value when it runs, using the type baseline. Same-type daughters inherit current values. A type change takes the new type's defaults. See the [six-pair example](../examples/immune_heterogeneity/README.md).

## Cell behavior rules

Put typed rules directly in `rules`. Each row specifies a cell, signal, response, behavior, limit, half-max and Hill power. Set `apply_to_dead: true` where appropriate.

```yaml
rules:
  - cell: tumor
    signal:
      substrate: oxygen
    response: decreases
    behavior: necrosis
    limit: 0
    half_max: 5
    hill: 4
```

A selector with no target is a string such as `pressure` or `cycle_entry`. Use a block mapping for a targeted selector, such as `contact: tumor` under `signal`. In Python, construct the corresponding typed record, such as `pc.Signal(kind="contact", cell="tumor")`. The `Signal` and `Behavior` records list supported selectors and their target fields. [Rule schema](../src/schema/run.fbs)

With `finite_voronoi`, use `sheet_area_um2` for a cell's clipped area or `sheet_local_area_um2` for the mean area of nearby cells. Both signals and their `half_max` use µm². The mean includes the cell with weight 1 and other attached cells within twice the sheet radius R with weight `(1 − d²/(4R²))²` at center distance d. Cells outside the sheet contribute nothing and have zero area signals. Neither signal requires anchorage.

The `sheet_free_edge_fraction` signal measures exposed length divided by perimeter. An isolated attached cell has a value of one. A fully surrounded cell and a cell outside the sheet both have zero. The exposure includes free arcs bordering gaps inside the tissue. Use a dimensionless `half_max`. This signal requires `finite_voronoi`.

The engine samples sheet geometry from current positions before each phenotype update, including the first one. The resulting behavior persists until the next update. The snapshot areas, `sheet_free_edge_um` and `sheet_perimeter_um` describe positions at save time, which may have changed since the rule ran.

Use `migration_speed_fraction` to slow cells while keeping differences in their assigned speeds. Its baseline is 1 and its dimensionless limit must be in [0, 1]. Each motility redraw multiplies the current `migration_speed` by the latest fraction from the phenotype step. A decrease toward zero at half saturation therefore halves both a 1 µm/min speed and a 3 µm/min speed. Repeated evaluations use the original speeds. If an absolute `migration_speed` rule also runs, it sets the speed before scaling. Snapshots report the speed, the fraction when configured and the current `motility_vector`, which persists between redraws.

The `contractile_strain` behavior requires `spreading.traction` on the targeted cell type. Supply a nonnegative dimensionless limit. A phenotype update sets the target strain. The following plate updates use it to set the equilibrium traction, including local coating coverage. The load approaches that equilibrium over `spreading.traction.relaxation_min`. Models with this rule expose the target in `plate_contractile_strain` alongside the current load in `plate_traction_pN`.

List external CBHG v3 CSV files under `rule_files`. The engine loads typed rules first, then enabled files, keeping the order of entries in each list. Resolve relative filenames from the YAML file’s directory or the Python model’s input root. A file is enabled by default. Set `enabled: false` to skip it.

```yaml
rule_files:
  - filename: cell_rules.csv
```

In Python, use `pc.Model(rule_files=[pc.RuleFile(filename="cell_rules.csv")])`.

CSV columns are cell, signal, response, behavior, limit, half-max, Hill power and the numeric apply-to-dead flag. Use canonical model identifiers in all selectors.

To migrate a draft PCM2 model, move entries from enabled `rows` wrappers directly into `rules`. Move external CSV entries to `rule_files`, keeping `filename` and any `enabled: false` setting. Move inline CSV into a file or express it as typed rules. Regenerate binary inputs from the updated model.

Rules evaluate during phenotype updates in signal order for each cell type and target. Pressure and contacts come from the most recent mechanics pass. A type-specific contact count includes live and dead neighbors. Cycle rates affect the current live-cycle update, substrate rates take effect at the next field exchange, attack rates apply at subsequent mechanics passes, and transformation rates apply at the next phenotype update. See the [paired tumor–immune example](python-and-yaml-example.md#compare-the-inputs).

## GPU settings

- `options.gpu_mechanics_bin_width` accepts 10, 15 or 30 µm. Spatial traversal defaults to 10 µm. Ordered contacts use 30 µm.
- `options.gpu_spring_degree` reserves a positive maximum number of links per slot. The engine rejects budgets below the model requirement.
- [Launch settings](user-guide.md#launch-settings) cover cell capacity, GPU count, checkpoints, snapshot format and diagnostics.
