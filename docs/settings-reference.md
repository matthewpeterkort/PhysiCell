# PhysiCell settings support

Use this reference when setting keys in Python's `Model.settings`, writing YAML, or moving a PhysiCell 1.14.2 model to the CUDA engine. The baseline is the upstream release and its example XML. [Archived PhysiCell user guide (PDF)](https://raw.githubusercontent.com/MathCancer/PhysiCell/1.14.2/documentation-deprecated/User_Guide.pdf) · [PhysiCell 1.14.2 settings example](https://github.com/MathCancer/PhysiCell/blob/1.14.2/config/PhysiCell_settings.xml)

**Supported** settings affect the CUDA run. **Limited** settings work within the documented constraints. Arbitrary project parameters and plug-in settings depend on the project that reads them.

## Convert an XML model

Use `Model.from_xml(path)` to import XML in [Python](user-guide.md#simulate-a-model). To produce a standalone YAML file, use the converter script.

```sh
python3 scripts/convert_model_xml.py path/to/PhysiCell_settings.xml path/to/model.yaml
./project_gpu --validate path/to/model.yaml
```

The CLI resolves relative CSV and field paths from the working directory. Python resolves them from the imported model's directory or the explicit `input_root`. Saved Python model YAML contains absolute input paths, so it can be run from a different working directory. Validation loads the inputs and checks supported features without initializing the GPU runtime. The converter translates structure and may retain keys the runtime ignores, so successful conversion and validation alone do not establish CPU/GPU equivalence.

Most tags keep their names. XML attributes become mapping keys. An element with both attributes and text usually stores the text under `value`. For example, `<Dirichlet_boundary_condition enabled="true">38</Dirichlet_boundary_condition>` becomes `Dirichlet_boundary_condition: {enabled: true, value: 38}`. Most XML `units` attributes are dropped. Choose consistent units throughout the model. Unit labels do not rescale values.

| Upstream XML | YAML |
| --- | --- |
| `microenvironment_setup/variable` | `microenvironment_setup.substrates[]` |
| `Dirichlet_options/boundary_value` | `Dirichlet_options[]` |
| `cell_definitions/cell_definition` | `cell_definitions[]` |
| `cycle/phase_transition_rates/rate` and legacy `transition_rates/rate` | `cycle.phase_transition_rates[]` |
| `phase_durations/duration` | `phase_durations[]` |
| `standard_asymmetric_division/asymmetric_division_probability` | `standard_asymmetric_division.probabilities[]` |
| `death/model` | `death[]` |
| `secretion/substrate` | `secretion[]` |
| `cell_adhesion_affinities/cell_adhesion_affinity` and `chemotactic_sensitivities/chemotactic_sensitivity` | `cell_adhesion_affinities[]` and `chemotactic_sensitivities[]` |
| `live_phagocytosis_rates/phagocytosis_rate`, `attack_rates/attack_rate`, `fusion_rates/fusion_rate`, `transformation_rates/transformation_rate` | A list at each plural key |
| `initial_parameter_distributions/distribution` | `initial_parameter_distributions.distributions[]` |
| `cell_rules/rulesets/ruleset` | `cell_rules[]` |

## Domain, clock and output

The upstream XML element `<domain><use_2D>true</use_2D></domain>` selects planar geometry. In YAML, put `use_2D` alongside the bounds and spacings.

```yaml
domain:
  x_min: -500
  x_max: 500
  y_min: -500
  y_max: 500
  z_min: -10
  z_max: 10
  dx: 20
  dy: 20
  dz: 20
  use_2D: true
```

| YAML path | Support and effect |
| --- | --- |
| `domain.{x_min,x_max,y_min,y_max,z_min,z_max,dx,dy,dz}` | Required. Supply increasing bounds on the active axes and positive voxel spacings. Use equal spacings for 3D and equal `dx` and `dy` for 2D. |
| `domain.use_2D` | Supported. Defaults to false. In 2D, the engine replaces the supplied Z bounds with one layer of thickness `dz` centered at zero, and projects positions, movement and division into the XY plane. Radii and volume parameters retain their usual units. |
| `overall.max_time` | Required. Nonnegative simulated duration. The loop can start a step at the requested limit. Read the resulting time in `run.json`. |
| `overall.{time_units,space_units}` | Supported as labels. |
| `overall.{dt_diffusion,dt_mechanics,dt_phenotype}` | Supported. Positive step lengths. Defaults are 0.01, 0.1 and 6, respectively. |
| `save.folder` | Supported. Defaults to `output`. Override with `--run-dir`. |
| `save.full_data.{enable,interval}` | Supported. Saves are off unless enabled or overridden with `--snapshots on`. The default interval is 60 simulated time units. Enabled saves include initial, scheduled and final frames. |
| `options.random_seed` | Supported. Use an unsigned integer, `random` or `system_clock`. With no `options` block the seed is 0. An `options` mapping without a seed uses the clock. A typed integer `user_parameters.random_seed` takes precedence in existing files. Passing `seed=` explicitly to Python's `Model` replaces this legacy override. A common seed does not guarantee the same CPU and CUDA trajectories. |
| `options.{virtual_wall_at_domain_edge,disable_automated_spring_adhesions}` | Supported. The wall applies forces near the domain edge. Disabling automated springs turns off the built-in attachment/detachment mechanism. |
| `options.legacy_cell_defaults_copy` | Supported. Enables legacy copying of implicit default-cell settings during type inheritance. |

## Microenvironment

| YAML path | Support and effect |
| --- | --- |
| `microenvironment_setup.substrates[].{name,units,initial_condition}` | Supported. Provide one to eight substrates. `name` identifies the field in cell definitions and rules. List order determines field storage. The optional XML `ID` does not control storage order. `initial_condition` sets the starting concentration throughout the field. |
| `substrates[].physical_parameter_set.{diffusion_coefficient,decay_rate}` | Supported. Diffusion has units of length squared per time and decay has units of inverse time. |
| `substrates[].Dirichlet_boundary_condition.{enabled,value}` | Supported. Sets a fixed concentration on exterior faces for that substrate. The engine reapplies it after cell exchange. Disabled faces use no flux. |
| `substrates[].Dirichlet_options[].{ID,enabled,value}` | Supported. Overrides each named face using `xmin`, `xmax`, `ymin`, `ymax`, `zmin` or `zmax`. In 2D, only XY faces affect the field. An omitted value uses the substrate boundary default. |
| `microenvironment_setup.options.initial_condition.{enabled,type,filename}` | Supported. Load a spatially varying field from `csv` (also `CSV`) or MATLAB v4 (`type: matlab`). Supply voxel coordinates and concentrations. Substrates omitted from CSV use their configured initial concentrations. |
| `microenvironment_setup.options.track_internalized_substrates_in_each_agent` | Supported. Tracks net substrate exchange per cell, splits the amounts on division, and transfers them on ingestion and fusion. The stock molecular defaults release zero on removal. |

### Assay medium schedule

`medium_schedule[]` applies an instantaneous, well-mixed assay operation to one substrate field at a diffusion-step boundary. Each entry requires `time` (nonnegative, aligned with `dt_diffusion`, at most `max_time`), `substrate`, `fraction`, and optional `action` (`replace`, the default, or `evaporate`). A `replace` event with `concentration` (default zero, finite and nonnegative) maps every voxel concentration to `(1 - fraction) × C + fraction × C_fresh`; an `evaporate` event with `0 ≤ fraction < 1` maps every voxel to `C / (1 - fraction)` and rejects a concentration value. Duplicate events for the same step and substrate are rejected, as are unknown keys and unaligned times. The operation is uniform across all voxels (a well-mixed medium approximation; it does not track a separate medium-volume state). Snapshots/checkpoints preserve the field and the schedule cursor so resume does not repeat an event. In Python use `MediumChange(time=..., substrate=..., action=..., fraction=..., concentration=...)` with `Model(..., medium_schedule=[...])` or `model.settings["medium_schedule"]`. These are explicit assay inputs, not a parameter fit; sampling that removes fluid without changing well-mixed concentration needs no concentration event.

## Cell definitions

Set a unique `name` and nonnegative unique integer `ID` on each entry in `cell_definitions[]`. The first entry provides the default definition. Define parents before their children and use `parent_type` to name an explicit parent. Other types inherit from the default definition. In the table, phenotype paths are relative to one cell definition.

| YAML path | Support and effect |
| --- | --- |
| `phenotype.cycle.{code,name}` | Supports advanced Ki67 (`0`), basic Ki67 (`1`), basic flow cytometry (`2`), Live (`5`), separated flow cytometry (`6`), and cycling–quiescent (`7`). Legacy codes `3` and `4` use Live. Cell definitions inherit the advanced Ki67 default unless an ancestor or the definition supplies a cycle. |
| `phenotype.cycle.phase_transition_rates[].{start_index,end_index,fixed_duration,value}` | Supported for all standard cycles. `value` is a transition rate per unit time. |
| `phenotype.cycle.phase_durations[].{index,fixed_duration,value}` | Supported for all standard cycles. Use a phase duration in simulation time units. Durations are applied after transition rates if both are present. |
| `phenotype.cycle.standard_asymmetric_division.enabled` and `probabilities[].{name,value}` | Supported. The entries set daughter type probabilities by target name. |
| `phenotype.death[].{code,name,death_rate}` | Limited to the standard apoptosis (code `100`) and necrosis (code `101`) models. Both models must be present in the resolved phenotype, with zero rates allowed. |
| `phenotype.death[].{phase_transition_rates,phase_durations}` | Supported for standard death phases. Entries use the same rate and duration shape as `cycle`. YAML also accepts the legacy `transition_rates` spelling here. |
| `phenotype.death[].parameters.{unlysed_fluid_change_rate,lysed_fluid_change_rate,cytoplasmic_biomass_change_rate,nuclear_biomass_change_rate,calcification_rate,relative_rupture_volume}` | Supported. Controls volume and calcification during death and the rupture threshold. |
| `phenotype.volume.{total,fluid_fraction,nuclear,calcified_fraction,relative_rupture_volume}` | Supported. Sets initial volumes, fractions and the relative rupture threshold. The engine derives cell geometry from volume. |
| `phenotype.volume.{fluid_change_rate,cytoplasmic_biomass_change_rate,nuclear_biomass_change_rate,calcification_rate}` | Supported. Controls live-cell volume dynamics and calcification. |
| `phenotype.mechanics.{cell_cell_adhesion_strength,cell_cell_repulsion_strength,relative_maximum_adhesion_distance}` | Supported. Sets cell pair force coefficients and the interaction range relative to radius. |
| `phenotype.mechanics.cell_adhesion_affinities[].{name,value}` | Supported. Sets adhesion affinity toward the named cell type. |
| `phenotype.mechanics.options.{set_relative_equilibrium_distance,set_absolute_equilibrium_distance}` | Supported. Each takes `enabled` and `value`. These settings recompute cell adhesion. Absolute distance is applied after relative distance when both are enabled. |
| `phenotype.mechanics.{attachment_elastic_constant,attachment_rate,detachment_rate,maximum_number_of_attachments}` | Supported. Controls automatic springs. Per-type limits and reserved GPU adjacency space both matter. |
| `phenotype.motility.{speed,persistence_time,migration_bias}` | Supported. Sets active speed, persistence time and the weight of the biased component of migration. |
| `phenotype.motility.options.{enabled,use_2D}` | Supported. Can restrict active motility to XY in a 3D domain. A 2D domain constrains the entire run to XY. |
| `phenotype.motility.options.chemotaxis.{enabled,substrate,direction}` | Supported. Names one substrate and selects migration toward or away from its gradient. |
| `phenotype.motility.options.advanced_chemotaxis.{enabled,normalize_each_gradient}` and `chemotactic_sensitivities[].{substrate,value}` | Supported. Combine gradients with signed substrate weights and optionally normalize each gradient before combining. |
| `phenotype.secretion[].{name,secretion_rate,secretion_target,uptake_rate,net_export_rate}` | Supported. Sets secretion toward a saturation concentration, uptake and a net export term for a named substrate. |
| `phenotype.metabolism.uptake[].{substrate,max_rate,half_saturation,hypoxic_uptake_factor}` | Optional [saturable uptake](#saturable-uptake) for living cells. The optional hypoxia multiplier defaults to one. Available in Python and YAML. |
| `phenotype.metabolism.membrane[].{substrate,kin,kout,initial_concentration,lysis_release_fraction,ingestion_transfer_fraction}` | Optional [reversible membrane exchange](#reversible-membrane-exchange) with an intracellular pool. `kin` and `kout` are positive membrane mass-transfer coefficients in micron/min; initial concentration is nonnegative mM; optional lysis release and ingestion transfer fractions are in [0,1] and default to zero and one respectively. Available in Python as `MembraneExchange`. |
| `phenotype.metabolism.glycolysis` | Optional [lactate release](#glucose-dependent-lactate-release) based on the glucose allocated to a cell. |
| `phenotype.metabolism.conversions[]` | Optional [substrate-to-product release](#substrate-conversions) for any uptake substrate and named product field. |
| `phenotype.cell_interactions.{dead_phagocytosis_rate,apoptotic_phagocytosis_rate,necrotic_phagocytosis_rate}` | Supported. The general dead-cell rate supplies defaults for apoptosis and necrosis. Explicit category rates override it. |
| `phenotype.cell_interactions.{live_phagocytosis_rates,attack_rates,fusion_rates}[].{name,value}` | Supported. Sets the per-target rates by cell type name. |
| `phenotype.cell_interactions.{attack_damage_rate,attack_duration}` | Supported. Controls damage dealt over an attack and expected attack duration. |
| `phenotype.cell_integrity.{damage_rate,damage_repair_rate}` | Supported. Controls the cell's own damage accumulation and repair. |
| `phenotype.cell_transformations.transformation_rates[].{name,value}` | Supported. Sets the rate of transformation to each named cell type. |
| `custom_data.<name>.{value,units,conserved}` | Limited to a common layout across cell types. A value can be a scalar or a comma-separated vector. For example, the upstream `custom_data.sample` is a model-defined field. Conserved quantities split on division. |

### Saturable uptake

Each entry binds one existing substrate to one Michaelis–Menten curve. Use `min` for time, `micron` for distance and `mM` or `uM` for concentration. Supply a positive `max_rate` in fmol/cell/min and a positive `half_saturation` in the field's concentration units. A field in mmHg needs a separate conversion to dissolved concentration before use. See the [HCT116 example](../examples/metabolism/README.md) for Python and YAML.

At each diffusion step, ordinary secretion, linear uptake and export run first. For a local concentration `C`, a living cell requests `max_rate × C / (half_saturation + C)`. All cells requesting that nutrient in the same voxel see the same concentration. If their combined demand over the step exceeds the available amount, each receives the same fraction of its request. A positive `hypoxic_uptake_factor`, defaulting to one, scales `max_rate` linearly as the cell's `phenotype.adaptation` memory rises from zero to one. It requires a configured adaptation response and is rejected when the same substrate also sets `glycolysis.hypoxic_uptake_factor`. Metabolic release follows all uptake, then fixed faces replenish the medium. Check sensitivity to `dt_diffusion` when depletion is fast.

An omitted block inherits the parent's kinetics. Supplying `metabolism` replaces the uptake collection and any inherited glycolysis settings together. Use `uptake: []` or `Metabolism()` to clear both. For a given cell type and substrate, leave the linear `uptake_rate` at zero and omit linear uptake overrides from CSVs, distributions and rules. Other cell types can use linear uptake on the same field.

Both snapshot layouts expose `metabolic_uptake_<substrate>` in fmol/min for each active nutrient. The value is the last realized rate. It starts at zero for new cells, including daughters. At the next exchange a dead or out-of-domain cell reports zero. Internalized amounts, when enabled, include this exchange in the existing field concentration times voxel volume units. These amounts track net exchange and say nothing about downstream reactions.

### Reversible membrane exchange

Add `membrane` alongside `uptake` when a substrate should enter and leave a living cell through a reversible membrane compartment instead of disappearing directly from the medium. In Python use `Metabolism(uptake=[...], membrane=[MembraneExchange(substrate="glucose", kin=..., kout=..., initial_concentration=0)])`; in YAML add `membrane` entries with those keys. The substrate must have an uptake curve, which supplies the intracellular Michaelis–Menten consumption maximum and half-saturation (including its optional hypoxia factor). `kin` and `kout` must be positive and finite, `initial_concentration` nonnegative and finite, and each substrate can appear only once.

For a cell of volume `V` in cubic microns, surface scaling is `V^(2/3)`; the membrane molar rate in fmol/min is

`U = 1e-3 × V^(2/3) × (kin × C_out - kout × C_in)`,

with both concentrations in mM and `kin`/`kout` in micron/min (Mao et al. 2018 S1 Eq. S8). The pool amount in fmol is `A_in = C_in × V × 1e-3`. Within a diffusion step the engine solves the coupled backward-Euler exchange, intracellular consumption `max_rate × C_in / (half_saturation + C_in)`, and shared external concentration for each voxel; this preserves nonnegativity and mass balance when supply is finite and stays stable for fast membrane rates. Net membrane exchange can be inward or outward. Other cell types using direct uptake on the same field are included in the same voxel balance, and living cells sharing a voxel see one post-exchange concentration. The cell's current volume sets pool capacity, so division preserves concentration by splitting the pool with the volume. Initialization uses the configured concentration and current volume; ingestion transfers the ingesting cell type's configured `ingestion_transfer_fraction` (default one) of the target pool and discards the remainder; checkpoint/restart preserves it; type changes keep the existing contents.

Snapshots add `metabolic_consumption_<substrate>` (realized intracellular consumption, fmol/min) and `intracellular_<substrate>` (pool concentration, mM) alongside the existing `metabolic_uptake_<substrate>` (now net membrane exchange, signed fmol/min). Glycolysis and conversion pathways whose source substrate uses membrane exchange release product from realized intracellular consumption rather than net import, avoiding double counting while the pool fills or exports. Rules can read `metabolic consumption of <substrate>` and `intracellular concentration of <substrate>`; these require a matching membrane entry. Leaving `membrane` empty preserves the original direct extracellular uptake path.

An optional `lysis_release_fraction`, defaulting to zero, controls release of the intracellular membrane pool on death: at the next diffusion exchange after lysis-phase entry (for example the standard necrosis `necrolysed` phase), or immediately before apoptotic/other removal if no lysis phase occurred, the configured fraction of the remaining pool is added to the containing voxel (fmol pool amount × fraction × concentration per fmol); the rest of that substrate's pool is discarded and the pool is set to zero so release cannot repeat. A zero fraction preserves the previous behavior and leaves the pool unchanged until removal. `fraction_released_at_death` in snapshots reports the configured lysis fraction for each membrane substrate and zero elsewhere, while `fraction_transferred_when_ingested` reports the configured ingestion transfer fraction (one by default outside membrane entries). These mechanisms apply to the membrane intracellular pool, not to the net-exchange `internalized_total_substrates` tracker. No HCT116 release or transfer fraction is fitted by this implementation.

### Glucose-dependent lactate release

Set `Metabolism(glycolysis=Glycolysis(...), uptake=[...])` in Python or add a `glycolysis` block alongside `uptake` in YAML. Declare two distinct concentration fields. The keys `glucose` and `lactate` default to those field names. The glucose field must have an uptake curve. Release in fmol/min equals realized glucose uptake times `lactate_per_glucose`, a required molar yield between zero and two inclusive. The upper bound follows from the carbon in one glucose molecule and [the glycolytic pathway](https://pmc.ncbi.nlm.nih.gov/articles/PMC10971686/). The calculation models immediate export. It omits stored carbon, other fuels, ATP and pH.

For an oxygen response, configure `phenotype.adaptation` with a separate oxygen field, `threshold` in field units, positive `induction_time` and `recovery_time` in minutes, and optional `initial` memory from zero to one. Below threshold the memory approaches one exponentially. At or above threshold it decays toward zero. Each exchange uses memory at the start of that step. The glucose maximum and yield interpolate linearly from the baseline values to `max_rate × hypoxic_uptake_factor` and `hypoxic_lactate_per_glucose`. The multiplier is positive and defaults to one. The second yield defaults to the first. [The HCT116 comparison](../examples/metabolism/README.md#test-lactate-release) distinguishes the measured inputs from the assumptions.

Read `metabolic_release_<substrate>` in either snapshot layout or use `metabolic release of lactate` in a rule on the producing type. The value is the last release rate in fmol/min, before other processes change the field. Cells can consume the released lactate from the next diffusion step onward. Internalized substrate tracking subtracts export, so a net producer can have a negative balance.

### Substrate conversions

Add `conversions` alongside `uptake` when a product should be released in proportion to a different uptake substrate. In Python use `Conversion(substrate=..., product=..., yield_per_uptake=...)`; in YAML add entries with those keys and optional `hypoxic_yield_per_uptake`. Both substrate and product must name existing concentration fields and the substrate must have an uptake curve. `yield_per_uptake` is the released product in fmol per fmol of realized substrate uptake and must be finite and nonnegative. The optional `hypoxic_yield_per_uptake` defaults to the normal yield and interpolates linearly with `phenotype.adaptation` memory; it requires a configured hypoxia response with oxygen distinct from the conversion substrate and product. Each cell type may have at most one release pathway per product, including `glycolysis`. Like glycolysis, release follows all uptake in the same step and is exposed as `metabolic_release_<product>`. The calculation is an effective stoichiometric conversion; it does not impose carbon or nitrogen conservation or represent intracellular intermediates.

## Initial cells

| YAML path | Support and effect |
| --- | --- |
| `user_parameters.number_of_cells.{type,value}` | Required. Use `type: int` and the number of randomly generated cells **per cell type**. Use zero for CSV-only initialization. |
| `initial_conditions.cell_positions.{enabled,type,folder,filename}` | Supported for `csv`. Use the bundled [cell CSV](../examples/tumor_immune/cells.csv) as a format example. Detailed CSVs can set per-cell uptake, secretion targets, net export, adhesion affinities, attachment limits, and other supported behavior and custom values. |
| `cell_definitions[].initial_parameter_distributions.enabled` and `distributions[].{enabled,behavior,type,check_base}` | Limited to supported initial overrides. Both `enabled` fields and `check_base` default to true when absent. `check_base` enables checking the configured base behavior against the sampling range. |
| `distributions[].{min,max,mu,sigma,lower_bound,upper_bound}` | Use `min` and `max` for `Uniform` or `LogUniform`. Use `mu` and `sigma` for `Normal`, `LogNormal` or `Log10Normal`, with optional truncation bounds. Normal distributions require positive `sigma` and an open sampling interval. |

The engine accepts per-cell volume, custom scalars, secretion and uptake rates, secretion targets, net export, adhesion affinities, attachment limits, apoptosis and necrosis rates, migration speed, movability, damage and repair rates, and the interaction settings below. Per-cell migration bias and cycle entry still produce a validation error.

### Individual attack and recognition settings

Use these names as detailed CSV headers or distribution behaviors. Replace `tumor` and `CD8` with the names in your model. Each value must be finite, nonnegative and fit the selected precision.

| Behavior | Set on | Effect |
| --- | --- | --- |
| `attack tumor` | Attacker | Rate per minute of starting an attack against a nearby live tumor cell. |
| `immunogenicity to CD8` | Target | Multiplier on the rate of new attacks by CD8 cells. Zero prevents initiation. |
| `attack damage rate` | Attacker | Damage delivered per minute of attack. The separate `damage rate` describes damage a cell accumulates on its own. |
| `attack duration` | Attacker | Mean duration in minutes. The engine tests for release after delivering damage each mechanics step. A duration of zero gives a single step per engagement. |

Blank or `skip` CSV entries leave the value unchanged. The engine applies distributions after the CSV, in declaration order. The initial snapshot shows the resulting values. A rule targeting the same behavior replaces that value when the rule runs, using the cell type's baseline. Same-type daughters inherit the current values. A type change resets them to the new type's defaults.

The [six-pair example](../examples/immune_heterogeneity/README.md) shows how to separate attack initiation, damage delivery and repair.

## Cell behavior rules

`cell_rules[].{enabled,protocol,version,format,folder,filename}` loads a CSV ruleset. Enable it and provide a filename. The defaults for enabled sets are `CBHG`, `3.0` and `csv`. Each row gives cell type, signal, direction, behavior, response endpoint, half-max, Hill power and the numeric apply-to-dead flag. A Figure 4 example is `tumor,pressure,decreases,cycle entry,0,0.25,3,0`.

| Kind | Supported names |
| --- | --- |
| Inputs | Extracellular substrate concentrations, internalized amounts, metabolic uptake and release, hypoxia memory, gradient magnitude, volume, time, custom scalars, pressure, damage, damage delivered, attacking, total attack time, death state, and live, dead, apoptotic, necrotic, and cell-type contacts. Basement membrane and other-dead contacts read zero in stock models. |
| Targets | Substrate exchange, custom scalars, cycle entry and phase exit rates, apoptosis and necrosis, motility and chemotaxis, movability, damage and repair, adhesion and repulsion, attachment and detachment, phagocytosis, fusion, attack settings, immunogenicity, type transformation, and asymmetric division probabilities. |

Behavior aliases share one rule per cell type and target. Their signals are processed in file order.

The signal `metabolic uptake of glucose` reads that cell's most recent realized glucose uptake in fmol/min. Substitute the configured nutrient name for `glucose`. The cell type must have a matching uptake curve. A cycle rule can use this signal even when competition has just emptied the voxel. Adding uptake alone leaves the cycle and death rates unchanged.

Pressure and contacts come from the most recent mechanics pass. A contact count for a named type includes live and dead neighbors of that type. Rules evaluate during phenotype updates. Cycle rates apply to the current live-cycle update, substrate rates to subsequent field exchange, attack rates to subsequent mechanics passes, and transformation rates to the next phenotype update. See the [extended tumor–immune example](../examples/tumor_immune_extended/README.md) for a model that uses these inputs.

## CUDA-specific settings

- `options.gpu_mechanics_bin_width` accepts 10, 15 or 30 µm. The spatial traversal default is 10 µm. Ordered contacts use 30 µm.
- `options.gpu_spring_degree` reserves a positive maximum number of links per slot. The engine rejects an explicit budget below the model requirement.
- [Scheduled insertion](user-guide.md#schedule-cell-insertion) uses `cell_insertions[].{time,positions}`.
- [Glioblastoma extension settings](user-guide.md#enable-the-glioblastoma-model-extension) live under `extensions.glioblastoma`.
- [Launch settings](user-guide.md#launch-settings) cover capacity, GPU count, checkpoints, snapshot format and diagnostics.

When adding support for an upstream setting, update its entry here and check the XML converter, host configuration reader and resident CUDA path. A converter accepting a setting is only the first of those checks.
