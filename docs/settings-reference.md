# PhysiCell settings support

Use this reference when setting keys in Python's `Model.settings`, writing YAML, or moving a PhysiCell 1.14.2 model to the CUDA engine. The baseline is the upstream release and its example XML. [Archived PhysiCell user guide (PDF)](https://raw.githubusercontent.com/MathCancer/PhysiCell/1.14.2/documentation-deprecated/User_Guide.pdf) · [PhysiCell 1.14.2 settings example](https://github.com/MathCancer/PhysiCell/blob/1.14.2/config/PhysiCell_settings.xml)

**Supported** settings affect the CUDA run. **Limited** settings work within the documented constraints. The [support gaps](#support-gaps) table records settings that are ignored or rejected and what would be required to support them. Arbitrary project parameters and plug-in settings depend on the project that reads them.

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

## Cell definitions

Set a unique `name` and nonnegative unique integer `ID` on each entry in `cell_definitions[]`. The first entry provides the default definition. Define parents before their children and use `parent_type` to name an explicit parent. Other types inherit from the default definition. In the table, phenotype paths are relative to one cell definition.

| YAML path | Support and effect |
| --- | --- |
| `phenotype.cycle.{code,name}` | Supports Live (code `5`) and advanced Ki67 (code `0`). Cell definitions inherit the advanced Ki67 default unless an ancestor or the definition supplies a cycle. |
| `phenotype.cycle.phase_transition_rates[].{start_index,end_index,fixed_duration,value}` | Supported for Live and advanced Ki67. `value` is a transition rate per unit time. |
| `phenotype.cycle.phase_durations[].{index,fixed_duration,value}` | Supported for Live and advanced Ki67. Use a phase duration in simulation time units. Durations are applied after transition rates if both are present. |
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
| `phenotype.cell_interactions.{dead_phagocytosis_rate,apoptotic_phagocytosis_rate,necrotic_phagocytosis_rate}` | Supported. The general dead-cell rate supplies defaults for apoptosis and necrosis. Explicit category rates override it. |
| `phenotype.cell_interactions.{live_phagocytosis_rates,attack_rates,fusion_rates}[].{name,value}` | Supported. Sets the per-target rates by cell type name. |
| `phenotype.cell_interactions.{attack_damage_rate,attack_duration}` | Supported. Controls damage dealt over an attack and expected attack duration. |
| `phenotype.cell_integrity.{damage_rate,damage_repair_rate}` | Supported. Controls the cell's own damage accumulation and repair. |
| `phenotype.cell_transformations.transformation_rates[].{name,value}` | Supported. Sets the rate of transformation to each named cell type. |
| `custom_data.<name>.{value,units,conserved}` | Limited to a common layout across cell types. A value can be a scalar or a comma-separated vector. For example, the upstream `custom_data.sample` is a model-defined field. Conserved quantities split on division. |

## Initial cells

| YAML path | Support and effect |
| --- | --- |
| `user_parameters.number_of_cells.{type,value}` | Required. Use `type: int` and the number of randomly generated cells **per cell type**. Use zero for CSV-only initialization. |
| `initial_conditions.cell_positions.{enabled,type,folder,filename}` | Supported for `csv`. Use the bundled [cell CSV](../examples/tumor_immune/cells.csv) as a format example. A detailed CSV can also set supported per-cell behavior and custom values. |
| `cell_definitions[].initial_parameter_distributions.enabled` and `distributions[].{enabled,behavior,type,check_base}` | Limited to supported initial overrides. Both `enabled` fields and `check_base` default to true when absent. `check_base` enables checking the configured base behavior against the sampling range. |
| `distributions[].{min,max,mu,sigma,lower_bound,upper_bound}` | Use `min` and `max` for `Uniform` or `LogUniform`. Use `mu` and `sigma` for `Normal`, `LogNormal` or `Log10Normal`, with optional truncation bounds. Normal distributions require positive `sigma` and an open sampling interval. |

Resident CUDA accepts per-cell volume, custom scalars, secretion rates, apoptosis and necrosis rates, migration speed, movability, and damage and repair rates. Recognized overrides outside this list, including per-cell migration bias and cycle entry, cause a validation error.

## Cell behavior rules

`cell_rules[].{enabled,protocol,version,format,folder,filename}` loads a CSV ruleset. Enable it and provide a filename. The defaults for enabled sets are `CBHG`, `3.0` and `csv`. Each row gives cell type, signal, direction, behavior, response endpoint, half-max, Hill power and the numeric apply-to-dead flag. A Figure 4 example is `tumor,pressure,decreases,cycle entry,0,0.25,3,0`.

| Kind | Supported names |
| --- | --- |
| Inputs | Extracellular substrate names, `pressure`, `damage`, `dead`, `contact with live cell`, `contact with dead cell`, `contact with <cell type>` |
| Targets | `<substrate> secretion`, `migration speed`, `apoptosis`, `necrosis`, `cycle entry`, `attack <cell type>`, `transform to <cell type>` and its `transition to <cell type>` synonym |

Behavior aliases share one rule per cell type and target. Their signals are processed in file order.

Pressure and contacts come from the most recent mechanics pass. A contact count for a named type includes live and dead neighbors of that type. Rules evaluate during phenotype updates. Cycle-entry rates apply to the current live-cycle update, attack rates to subsequent mechanics passes, and transformation rates to the next phenotype update. See the [extended tumor–immune example](../examples/tumor_immune_extended/README.md) for a model that uses these inputs.

## Support gaps

| Upstream setting or feature | Current behavior | Work needed for support |
| --- | --- | --- |
| `parallel.omp_num_threads` | Ignored. The CUDA run selects devices with `--gpus`. | A CPU/OpenMP execution path would be needed to apply this setting. |
| `save.SVG`, including `plot_substrate` and its `substrate`, `min_conc`, `max_conc` and `colormap` fields, and `save.legacy_data` | Ignored. CUDA snapshots use this engine's compact or legacy format. | Implement upstream SVG or legacy output writers. |
| Native XML and upstream MultiCellDS output | Use the XML converter and the engine's snapshot reader. | Native XML input and MultiCellDS export would each need a matching reader or writer. |
| `microenvironment_setup.options.calculate_gradients` | Ignored as a switch. CUDA obtains gradients as required by the model. | Implement an explicit global gradient policy if needed. |
| `microenvironment_setup.options.dirichlet_nodes.enabled` | Rejected when enabled. | Apply fixed concentrations at interior mesh nodes during diffusion. |
| `microenvironment_setup.options.track_internalized_substrates_in_each_agent` | Rejected when enabled in resident CUDA. | Store intracellular substrate amounts and account for uptake, release and division. |
| `options.legacy_random_points_on_sphere_in_divide` | Rejected when true. | Implement the legacy orientation sampler. |
| Additional cell cycle and death models | Resident CUDA rejects models outside the Live, advanced Ki67, apoptosis, and necrosis set. | Implement the phase entry, exit and transition behavior for each model. |
| `phenotype.cell_interactions.other_dead_phagocytosis_rate` | Parsed by the host config. CUDA simulates phagocytosis for apoptotic and necrotic cells. | Add support for other death states and use this rate when a target is in one of them. |
| `phenotype.mechanics.{cell_BM_adhesion_strength,cell_BM_repulsion_strength}` | Parsed by the host config. Resident CUDA does not use these coefficients. | Implement basement membrane forces and bind their coefficients. |
| `phenotype.cell_interactions.damage_rate` in older templates | Ignored under this name. Set damage dealt by attacks with `cell_interactions.attack_damage_rate`. Set intrinsic damage and repair under `cell_integrity`. | An import alias would need an explicit choice of semantics. |
| `phenotype.intracellular` and arbitrary model callbacks | Intracellular blocks are rejected. Project C++ callbacks do not load with YAML. | Port the intracellular solver or callback behavior and wire its model settings into the engine. |
| `cell_rules.settings`, other rule protocols and more CBHG targets/signals | The converter extracts rulesets. Enabled unsupported protocols, targets and signals are rejected. | Add mappings and runtime support for each additional protocol, signal or target. |
| Other `user_parameters.<name>` entries | Read and logged. Only `number_of_cells` and the legacy `random_seed` drive standalone engine behavior. | Model-specific settings need a runtime consumer. For example, the extended tumor–immune model uses a preparation script for upstream custom seeding. |
| Per-cell uptake, secretion saturation, net export, adhesion affinities and attachment limits | Supported as type defaults. Resident CUDA rejects initial overrides that alter these values per cell. | Add per-cell storage and use it in the corresponding kernels. |

## CUDA-specific settings

- `options.gpu_mechanics_bin_width` accepts 10, 15 or 30 µm. The spatial traversal default is 10 µm. Ordered contacts use 30 µm.
- `options.gpu_spring_degree` reserves a positive maximum number of links per slot. The engine rejects an explicit budget below the model requirement.
- [Scheduled insertion](user-guide.md#schedule-cell-insertion) uses `cell_insertions[].{time,positions}`.
- [Glioblastoma extension settings](user-guide.md#enable-the-glioblastoma-model-extension) live under `extensions.glioblastoma`.
- [Launch settings](user-guide.md#launch-settings) cover capacity, GPU count, checkpoints, snapshot format and diagnostics.

When adding support for an upstream setting, update its entry here and check the XML converter, host configuration reader and resident CUDA path. A converter accepting a setting is only the first of those checks.
