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
| `motility` | Sets speed, persistence and bias. `planar` restricts active migration to XY in 3D. Use `chemotaxis` for one substrate and `advanced_chemotaxis.sensitivities` for signed weights on several substrates. `temporal_chemotaxis` adds per-cell adaptation and tumble-biased reorientation; see [Temporal chemotaxis](#temporal-chemotaxis). |
| `secretion.<substrate>` | Supplies `rate`, saturation `target`, `uptake` and `export_rate` for ordinary exchange. |
| `interactions`, `transformations`, `integrity` | Set target-specific interaction and transformation rates, attack duration and damage, and intrinsic damage and repair. General dead-cell phagocytosis supplies defaults for apoptosis and necrosis. |
| `custom_data.<id>` | Supply a numeric scalar or vector with a common layout across cell types. `conserved: true` splits the quantity on division. Units default to `dimensionless`. |
| `plate_attachment`, `spreading`, `matrix_response` | Set per-type substrate attachment, spreading and contact guidance. See the [well schema](../src/schema/well.fbs) for coefficients, units and initial traction alternatives. |

In YAML, `sample: 1.0` under `custom_data` is a dimensionless scalar. Use a block with `value` and `units` to specify a unit. The typed Python form is `pc.CustomDatum(value=1.0)`.

### Temporal chemotaxis

`motility.temporal_chemotaxis` enables a per-cell adaptation state and run-and-tumble reorientation biased by the temporal change in a sensed substrate. Presence of the block with `enabled: true` selects temporal mode; `enabled` defaults to true when the block is present. Setting `enabled: false` disables temporal mode without using the remaining values. Whenever the block is present, though, the mandatory fields (`substrate`, `half_saturation`, `adaptation_time`, `tumble_response`) are still required and `substrate` must resolve to a declared substrate while reading the model. The coefficient finiteness and range checks, the `min`/`micron` unit requirement, and the chemotaxis and `migration_bias` combination checks apply only when temporal mode is enabled. Use one substrate name.

| Field | Type and units | Default and range | Meaning |
| --- | --- | --- | --- |
| `enabled` | Boolean | `true` when the block is present | Select temporal mode. |
| `substrate` | Substrate identifier | Required whenever the block is present | Substrate sampled at the cell's diffusion voxel. |
| `half_saturation` | Finite number in the substrate's field concentration units | Required, `> 0` | Receptor half-saturation `K`. |
| `adaptation_time` | Finite number in minutes | Required, `> 0` | Adaptation time constant `τ_a`. |
| `tumble_response` | Finite number | Required, `≥ 0` | Dimensionless tumble-bias sensitivity `α`. |
| `initial_adaptation` | Finite number | Optional, `0.0`, in `[0, 1]` | Initial per-cell adaptation `p_0`. |

An unknown substrate is rejected whenever the block is present. Enabled temporal mode requires `overall.time_units: min` and `overall.space_units: micron`. When enabled, validation also rejects non-finite coefficients, non-positive `half_saturation` or `adaptation_time`, negative `tumble_response`, `initial_adaptation` outside `[0, 1]`, non-positive `persistence_time`, and a negative speed. Temporal mode does not apply migration bias or gradient chemotaxis; validation rejects an enabled `chemotaxis` or `advanced_chemotaxis` block and any nonzero `migration_bias` rather than combining them with temporal mode.

For concentration `C` at the cell's diffusion voxel and adaptation `p`, using the pre-update `p` for the signal:

```
f(C) = max(C, 0) / (K + max(C, 0))
s = f(C) - p
p_next = f(C) + (p - f(C)) * exp(-dt / τ_a)
r = (1 / τ_run) * exp(-clamp(α * s, -30, 30))
q = 1 - exp(-r * dt)
```

`τ_run` is the cell's `persistence_time` in minutes, including rule overrides, and `dt` is the mechanics time step. Positive `s` reduces the redraw probability and negative `s` increases it. Each mechanics step updates adaptation for living, movable, in-domain motile cells even when no redraw occurs. With `dt = 0`, `p` is unchanged and `q = 0`. On a redraw, direction is sampled from the existing uniform-sphere or `planar` uniform-circle distribution and velocity is `speed × direction`; otherwise the previous velocity is preserved.

Temporal mode uses the exact exponential event probability `q = 1 - exp(-r * dt)` above. This is an intentional difference from legacy isotropic motility, whose redraw test uses the existing first-order hazard `dt / τ_run` (and, in the engine, redraws whenever `τ_run <= dt`). With `α = 0`, temporal mode is therefore exponential rather than first-order and does not match legacy event timing bit-for-bit.

Adaptation is runtime-resident and follows the cell:

- Seeding, scheduled insertion and slot reuse initialize `p` from the destination type's `initial_adaptation` (default `0.0`).
- Division copies `p` to the parent and daughter before any daughter type change. An asymmetric type change then resets the daughter to its destination type's `initial_adaptation`; the parent retains its value.
- Relocation and slot moves preserve `p`. A type change resets `p` to the destination type's `initial_adaptation`.
- Checkpoint saves and restores the stored value exactly. Restore does not re-seed `p` or consume random draws. A run with temporal mode disabled writes no adaptation segment.
- Death freezes `p` once the cell is dead; removal drops it. Ingestion and fusion do not transfer adaptation between cells.

Disabled temporal mode has no effect: omitting the block or setting `enabled: false` preserves the legacy motility path and random draws. Temporal mode emits no new snapshot columns; `p` is saved in checkpoints but is not exposed through a snapshot observation column.

```yaml
motility:
  enabled: true
  speed: 12
  persistence_time: 1
  temporal_chemotaxis:
    enabled: true
    substrate: nutrient
    half_saturation: 1
    adaptation_time: 2
    tumble_response: 2
    initial_adaptation: 0.25
```

The example assumes a declared `nutrient` substrate. The coarse default mechanics step (`0.1` min) is much longer than a typical bacterial run or tumble; use a smaller `overall.dt_mechanics` when the run-and-tumble dynamics need to be resolved.

## Metabolism

Use `min` for time, `micron` for distance and `mM` or `uM` for concentration in this mechanism. Coefficients and yields are model inputs. The [metabolism example](../examples/metabolism/README.md) shows how to configure the fields.

### Saturable uptake

In `metabolism.uptake.<substrate>`, supply positive `max_rate` in fmol/cell/min and `half_saturation` in the field's concentration units. A dissolved concentration field is required. For local concentration `C`, the request is `max_rate × C / (half_saturation + C)`. Where cells compete for limited voxel supply, requests are scaled by a common fraction.

Ordinary exchange runs first. Metabolic release follows uptake, then fixed faces replenish the medium. Keep linear uptake at zero for the same cell type and substrate, including CSV, distribution and rule overrides. Snapshot column `metabolic_uptake_<substrate>` reports the realized rate in fmol/min.

An omitted `metabolism` block inherits the parent mechanism. A replacement with `uptake: []` clears inherited uptake and glycolysis. In Python, use `pc.Metabolism(uptake=[])`.

### Reversible membrane exchange

Add `metabolism.membrane.<substrate>` with `kin` and `kout` in µm/min and an optional nonnegative `initial_concentration` in mM. With cell volume `V` in µm³, the signed membrane rate in fmol/min is `1e-3 × V^(2/3) × (kin × C_out - kout × C_in)`. Concentrations in this expression are in mM.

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
