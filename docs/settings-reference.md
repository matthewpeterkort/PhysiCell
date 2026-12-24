# PhysiCell settings support

Use this reference when setting keys in Python's `Model.settings`, writing YAML, or moving a PhysiCell 1.14.2 model to the CUDA engine. The baseline is the upstream release and its example XML. [Archived PhysiCell user guide (PDF)](https://raw.githubusercontent.com/MathCancer/PhysiCell/1.14.2/documentation-deprecated/User_Guide.pdf) · [PhysiCell 1.14.2 settings example](https://github.com/MathCancer/PhysiCell/blob/1.14.2/config/PhysiCell_settings.xml)

**Supported** settings affect the CUDA run. **Limited** settings work within the documented constraints. Arbitrary project parameters and plug-in settings depend on the project that reads them.

## Select a named model

Put complete native models under `records` and select one with `file.yaml#name`.
For example, the [well experiments](../tests/fixtures/wells/experiment.yaml)
work directly in both entry points.

```sh
./project_gpu --validate 'tests/fixtures/wells/experiment.yaml#mitotic_fidelity'
```

```python
from physicell import Model

model = Model.from_yaml("tests/fixtures/wells/experiment.yaml#mitotic_fidelity")
```

Resume requires the same record and unchanged input file. A literal filename
containing `#` takes precedence. Study recipes that generate cell positions
still need their preparation step.

## Check phenotype settings

Both `Model.from_yaml` and `project_gpu --validate` reject unknown phenotype
sections. Earlier versions accepted several names without using them. Move
`growth_control` to `growth`, `hypoxia_response` to `adaptation` and
`contact_guidance` to `matrix_response`. Remove `phenotype.geometry`. The
engine derives cell geometry from volume. Use `phenotype.spreading` for
the plate footprint. Validate the updated model before comparing runs
because a previously ignored setting can now affect the simulation.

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
| `domain.use_2D` | Supported. Defaults to false. In 2D, the engine replaces the supplied Z bounds with one layer of thickness `dz` centered at zero and projects motion onto XY. [Height-resolved plate mechanics](#height-resolved-plate-mechanics) adds physical height to this mesh. Radii and volume parameters retain their usual units. |
| `overall.max_time` | Required. Nonnegative simulated duration. The loop can start a step at the requested limit. Read the resulting time in `run.json`. |
| `overall.{time_units,space_units}` | Supported as labels. |
| `overall.{dt_diffusion,dt_mechanics,dt_phenotype}` | Supported. Positive step lengths. Defaults are 0.01, 0.1 and 6, respectively. |
| `save.folder` | Supported. Defaults to `output`. Override with `--run-dir`. |
| `save.full_data.{enable,interval}` | Supported. Saves are off unless enabled or overridden with `--snapshots on`. The default interval is 60 simulated time units. Enabled saves include initial, scheduled and final frames. |
| `options.random_seed` | Supported. Use an unsigned 32-bit integer (0 to 4294967295), `random` or `system_clock`. With no `options` block the seed is 0. An `options` mapping without a seed uses the clock. A typed integer `user_parameters.random_seed` takes precedence in existing files. Passing `seed=` explicitly to Python's `Model` replaces this legacy override. A common seed does not guarantee the same CPU and CUDA trajectories. |
| `options.{virtual_wall_at_domain_edge,disable_automated_spring_adhesions}` | Supported. The wall applies forces near the domain edge. Disabling automated springs turns off the built-in attachment/detachment mechanism. |
| `options.legacy_cell_defaults_copy` | Supported. Enables legacy copying of implicit default-cell settings during type inheritance. |

## Microenvironment

| YAML path | Support and effect |
| --- | --- |
| `microenvironment_setup.substrates[].{name,units,initial_condition}` | Supported. Provide one or more substrates within the [field capacity](#field-capacity). `name` identifies the field in cell definitions and rules. List order determines field storage. The optional XML `ID` does not control storage order. `initial_condition` sets the starting concentration throughout the field. |
| `substrates[].physical_parameter_set.{diffusion_coefficient,decay_rate}` | Supported. Diffusion has units of length squared per time and decay has units of inverse time. |
| `substrates[].Dirichlet_boundary_condition.{enabled,value}` | Supported. Sets a fixed concentration on exterior faces for that substrate. The engine reapplies it after cell exchange. Disabled faces use no flux. |
| `substrates[].Dirichlet_options[].{ID,enabled,value}` | Supported. Overrides each named face using `xmin`, `xmax`, `ymin`, `ymax`, `zmin` or `zmax`. In 2D, only XY faces affect the field. An omitted value uses the substrate boundary default. |
| `microenvironment_setup.options.initial_condition.{enabled,type,filename}` | Supported. Load a spatially varying field from `csv` (also `CSV`) or MATLAB v4 (`type: matlab`). Supply voxel coordinates and concentrations. Substrates omitted from CSV use their configured initial concentrations. |
| `microenvironment_setup.options.track_internalized_substrates_in_each_agent` | Supported. Tracks net substrate exchange per cell, splits the amounts on division, and transfers them on ingestion and fusion. The stock molecular defaults release zero on removal. |
| `buffer_model.{acid_field,initial_ph,water_p_kw,components[],share_voxel_response}` | Optional explicit equilibrium extracellular pH readout; `share_voxel_response` is an opt-in GPU reuse switch (default false); see [Extracellular buffer readout](#extracellular-buffer-readout). |

### Extracellular chemistry

Start from the [washout control in `records.reservoir`](../tests/fixtures/wells/experiment.yaml). The optional `well_fluid.chemistry` program runs in a finite well with named mobile fields, an optional plate coating and a positive `substeps` count per half-step. Omission disables both reaction work and storage. Fields in the program must have zero ordinary decay. Identify degradation products or record an explicit sink.

| Input | Units and meaning |
| --- | --- |
| `inventories` | Positive number of each conserved moiety per molecule of each participating substrate. Mobile species use their own field units, initial values and diffusivities. |
| `binding` | Each distinct `solute` + `partner` pair makes one mobile `complex` containing both inventories. Supply `association_per_mM_min` in mM⁻¹ min⁻¹ and `dissociation_per_min` in min⁻¹. Free partner is a finite reagent and enters or leaves with the medium. |
| `adsorption` | One free solute per site. Supply either total `capacity_fmol` or `capacity_fmol_per_um2` of wetted basal area. Set `initial_occupancy` from zero to one, the two binding rates and `loss_per_min`. Optional `site_weights` partition capacity among columns, e.g. a coated perimeter. Otherwise sites are uniform over the wet floor. Dissociation returns material. Irreversible loss frees a site and charges the loss ledger. This is a fixed plate coating, with no model for changing exposure of a vertical wall above the meniscus. |
| `conversions` | First-order `rate_per_min` on one `reactant`. Positive `products` coefficients specify yields consistent with the source inventory. `products: {}` explicitly records irreversible disappearance of the whole reactant. |
| `WellProtocol.extracellular_chemistry` | The same typed program. Include every mobile field in stock and wash recipes. Each monitored reference substrate carries one unit of its declared inventory. |

For each update the field first undergoes physical exchange, circulation, gas delivery and diffusion. Extracellular reactions run for half the transport interval, cellular exchange commits against the remaining free concentrations, then the other half runs. Additional chemistry substeps refine each half. The cell and bath cannot both spend the same molecule. This splitting is an approximation when entry and binding occur rapidly relative to the transport interval. Refine both clocks.

Within a reaction substep, irreversible surface loss is applied first. For free amounts A and B, bound C and local capacity V in fmol per mM, the change x solves dx/dt = k_on (A − x)(B − x)/V − k_off (C + x). This reversible pair is solved analytically in isolation. Surface partners are unoccupied sites. Each conversion requests A (1 − exp(−k dt)). Competing requests use the same opening amounts and are scaled by the limiting share of each required reactant. Only committed extents generate products. Products re-enter competition on the next substep. This rule preserves finite inventories but cannot resolve the order of unsampled molecular events.

```python
from dataclasses import replace
from physicell import Model, WellFluid

m = Model.from_yaml("tests/fixtures/wells/experiment.yaml#reservoir")
fluid = WellFluid.read(m.settings["well_fluid"])
plate, = fluid.chemistry.adsorption
locked = replace(plate, dissociation_per_min=0)
bath = replace(fluid.chemistry, adsorption=(locked,))
experiment = Model(settings=m.settings, well_fluid=replace(fluid, chemistry=bath))
```

`Snapshot.extracellular_fmol()` reads stationary bound and lost fmol per lateral column, signed net mobile binding and cumulative conversion fmol per voxel. The optional file layout `plate-then-extent-f64-le-v1` contains pairs of doubles in site-major order followed by channel-major doubles. `well_material_fmol()` sums the columns. The study ledger separates free exposure in nM, total dissolved inventory, other soluble forms, plate-bound material and extracellular loss. Never add reaction extent to the products it generated. The coated sites survive liquid exchange, cell movement, birth, death, washing, ingestion and removal. Only the exposed free field is available to a transporter of the solute. A transporter of a complex needs its own declaration. Checkpoint section `0x45434d01` preserves the sites and extents. Without chemistry, the existing snapshot and checkpoint payloads are unchanged.

## Well shape and local depth

Use [the measured height example in `records.meniscus`](../tests/fixtures/wells/experiment.yaml) to supply one height in µm per column. X varies fastest. A zero excludes the location from the liquid, the plate and the projection. A second choice is `well_fluid.geometry: {shape: disk, center_um: [450, 450], radius_um: 400}` for a mesh that contains the circle. In Python use `WellGeometry(shape="measured", depths_um=(50, 150, 0))` or `WellGeometry(shape="disk", center_um=(450, 450), radius_um=400)`. Pass it as `geometry` to `WellFluid` or `WellProtocol`. The protocol requires the actual wet area in µm². It derives a bounding square for a disk and square pixels for a measured map from `area_um2` and `mesh_xy`. `initial_ml` must match the wet volume. Keep the numerical mesh, positions and height measurements in the same frame.

### Numerical interpretation

- A disk uses πr² of active area with equal effective area assigned to columns whose centers are inside. The radial test also excludes points beyond the physical wall. A measured map uses dx × dy per wet column. For both, each of N layers receives one Nth of its local volume. At a fill change all local heights scale by the same ratio. The shape is prescribed throughout the experiment. There is no capillary equilibrium solve.
- Lateral conductance uses the common wet face, the smaller of adjacent heights times face width, divided by center spacing. An implicit finite-volume solve uses the actual local capacity. Vertical layers at the same relative height communicate laterally. This approximation requires refinement near steep slopes. All axes block transport across dry sites. Gas supply uses the top layer thickness at each site.
- Imported and scheduled cell centers must start wet. Generated cells use uniformly sampled wet sites and random offsets, falling back to the site center when an offset lies beyond the wall. A motion or division displacement that intersects a dry region is rejected. This implements an impermeable wall for centers. It does not resolve deformation or friction against that wall. The optical mask clips foreground. Density readouts needing a complete disk are missing where the disk crosses a dry region.
- `Snapshot.voxel_volumes_um3()` and the fourth column of `Snapshot.fields()` give local capacity. `Snapshot.well_mask(x_um, y_um)` locates the wet floor. For a recorded cell use `Snapshot.cell_liquid_columns()` to get the exact x-fastest lateral indices. World positions in FP32 output can round across a wall. This optional `well_fluid.cell_columns` file uses one little-endian uint32 per cell. Uniform wells and older snapshots return `None`. A position that rounds onto dry floor at import needs more precision. Placement and motion use the same floor map for every field. The optional `well_fluid.column_fraction` in snapshots gives each column's fraction of total liquid. `mesh.voxel_volume` remains the lattice average. Read the per-voxel values for integration. No extra history is needed on restart. The mask and solver coefficients reconstruct from the unchanged model and fill.
- For a measured evaporation flux at each site, multiply µm/min by wet area and duration, sum and divide by 10¹² for `evaporate_ml`. Set `evaporation_mask` on the top layer proportional to local effective area times flux divided by local volume. Set weights to zero on lower layers. This imposes an evaporative solvent loss with the leveling rule below.

## Delivery and circulation

The [nine by nine pulse in `records.delivery`](../tests/fixtures/wells/experiment.yaml) and [three-region circulation in `records.circulation`](../tests/fixtures/wells/experiment.yaml) are synthetic controls. In a `well_fluid.events` record, the optional `withdrawal_mask`, `addition_mask` and `evaporation_mask` are lists of nonnegative relative intensities, one per voxel, with x varying fastest, then y and z. Multiply by local liquid volume and normalize over wet voxels for each operation. Omission means uniform by volume. Require a positive volume and at least one wet weight for every mask. `duration_min` is an integer multiple of the diffusion interval. Zero or omission applies the entire operation at its stated boundary. Otherwise split the integrated volumes into equal parts starting at that boundary, with one receipt per substrate per step. Do not overlap operations.

Each step removes local conditioned medium, removes solvent without solute, then mixes the addition into that same region. A positive local surplus flows to deficits in proportion to their missing volumes to restore the target depth profile. This instantaneous leveling approximation does not resolve flow paths between source and destination. Use matching masks and amounts for strictly local exchange. A returned sample goes back to its source. With masks, `medium_events.csv` includes actual `withdrawn_fmol`. The normalized before and after sums equal volume-weighted mean concentration times the number of grid voxels. Use `liquid_receipts(...).withdrawn_fmol[step, field]` to obtain a measured withdrawal. The Python bank treats successive steps of a timed withdrawal as separate samples.

Use `well_fluid.circulation` for directed fluxes in µm³/min. Every `from_voxel` and `to_voxel` pair uses distinct wet zero-based indices. Incoming and outgoing flow must balance separately at every participating voxel. After the physical exchange, upwind transfer samples all donors together. The solver subdivides the tick until no outgoing amount exceeds its donor capacity, commits all destinations, then applies gas exchange and diffusion. Refine the transport clock to assess time resolution. The flux graph prescribes mixing, it cannot infer pipette shear or cell detachment. Removing all links removes the extra device work and storage.

```python
from dataclasses import replace
from physicell import LiquidFlow, Model, WellFluid

model = Model.from_yaml("tests/fixtures/wells/experiment.yaml#circulation")
fluid = WellFluid.read(model.settings["well_fluid"])
backward = tuple(LiquidFlow(from_voxel=e.to_voxel, to_voxel=e.from_voxel,
                            flux_um3_per_min=e.flux_um3_per_min) for e in fluid.circulation)
reversed_flow = Model(settings=model.settings, well_fluid=replace(fluid, circulation=backward))
```

## Exposure and copying at transitions

With `buffer_model`, the native `extracellular_ph` column records the last eligible transport sample. A new seed starts at the specified initial pH. Division and type changes keep the last sampled exposure until transport resamples each location. Before this change the newborn daughter and converted cells read initial pH briefly. A transient release or uptake rate still clears at birth.

For a rate-limited `replication` without an explicit fork program, two numerical debit corrections carry to the next transport update. A correction can change when a fully supplied round completes at working precision. It cannot license a debit from an empty pool. No biological setting changes. This costs two scalars per reserved slot only in a model with that copying mode. A new round, division, death or replacement clears the corrections. Relocation preserves them. The optional checkpoint section uses tag `0x524e4401`. Older files begin with zero correction on resume. Older executables cannot restore a file containing the new section. Compare the original numerical clocks when interpreting older trajectories.

## Field capacity

Each distinct soluble chemical has its own entry in
`microenvironment_setup.substrates`. Python and direct YAML use the
same ordered list. The field count is resolved when preparing a model.
Name-based rules, uptake, secretion, gas boundaries and
membrane aliases follow the order in that run. Use the unchanged input
for checkpoint replay. Reordering is a fresh run.

The engine stores a concentration for every field in every voxel. It
stores fixed secretion, saturation, uptake and export once per type and
field. A mutable secretion field costs one extra scalar per reserved
cell. Rules, asymmetric type changes and non-default
initial rates can require mutable columns. Both death columns are
independent. Weighted chemotaxis reads its configured field weights on
demand. Tracking every internalized substrate and enabling membrane
exchange each require a separate field-width row per cell. These
costs, available memory, grid and index ranges, and MAT output widths
constrain the model. The legacy eight-field bound is gone. The
[equilibrium buffer](#extracellular-buffer-readout) still accepts up to
eight components. A buffer component is separate from a transported
substrate.

No changes to model files are required. Older checkpoints preserve
their eight reserved secretion positions and death columns.

### Assay medium schedule

`medium_schedule[]` applies an instantaneous, well-mixed assay operation to one substrate field at a diffusion-step boundary. Each entry requires `time` (nonnegative, aligned with `dt_diffusion`, at most `max_time`), `substrate`, `fraction`, and optional `action` (`replace`, the default, or `evaporate`). A `replace` event with `concentration` (default zero, finite and nonnegative) maps every voxel concentration to `(1 - fraction) × C + fraction × C_fresh`; an `evaporate` event with `0 ≤ fraction < 1` maps every voxel to `C / (1 - fraction)` and rejects a concentration value. Duplicate events for the same step and substrate are rejected, as are unknown keys and unaligned times. The operation is uniform across all voxels (a well-mixed medium approximation; it does not track a separate medium-volume state). Snapshots/checkpoints preserve the field and the schedule cursor so resume does not repeat an event. In Python use `MediumChange(time=..., substrate=..., action=..., fraction=..., concentration=...)` with `Model(..., medium_schedule=[...])` or `model.settings["medium_schedule"]`. These are explicit assay inputs, not a parameter fit; sampling that removes fluid without changing well-mixed concentration needs no concentration event.

Use `action: return` with a positive `fraction` and no fresh concentration
to take a sample and return it to its original voxels at the same instant.
The Python equivalent is `MediumChange(time=30, substrate="drug", action="return", fraction=0.5)`.
This ideal sham leaves the liquid composition unchanged. It assumes no
storage interval or mixing between voxels. Omitting the schedule leaves
the well untouched.

Set top-level `track_medium: true` or pass `Model(track_medium=True, ...)`
to write `medium_events.csv`. The native operation records the time before
transport, the one-based schedule cursor, zero-based substrate index,
action, fraction, fresh concentration if applicable, voxel count and
the sums of the concentrations just before and after the update. To
convert a sum in mM to fmol, multiply by the uniform voxel volume in µm³
and by 0.001. A resumed run only writes newly executed operations. The
option adds no cell state or checkpoint bytes. Disabled runs skip the
reductions and file. Legacy per-field evaporation changes concentration
only and cannot account for physical volume loss.

### Physical transfers and evaporation

Use [well_fluid in `records.liquid`](../tests/fixtures/wells/experiment.yaml) for an explicit fill.
The initial volume in mL must agree with wet area times initial depth in
µm³ divided by 10¹². `domain.dz` is the initial depth of a mixed column.
Use minutes, microns and concentration fields in mM, µM or nM.
`medium_schedule` remains available for legacy fixed-capacity operations.
Choose one scheme for a run. Fixed faces and vascular exchange have
independent sources that this fluid ledger excludes.

```yaml
well_fluid:
  initial_ml: 1
  events:
    - {time: 1, withdraw_ml: 0.25, evaporate_ml: 0, add_ml: 0, fresh_mM: {}}
    - {time: 2, withdraw_ml: 0, evaporate_ml: 0, add_ml: 0.25, fresh_mM: {tracer: 0.01, marker: 0}}
```

Each event is a single ordered operation at a diffusion boundary.
Withdraw W from the current volume V, evaporate E of pure solvent,
then add A of the declared fresh mixture. The new volume is V − W − E + A.
With concentrations in the same units, the new concentration is
`((V − W) C + A Cfresh) / (V − W − E + A)`. For each solute,
the removal is W times its old concentration. All solutes are nonvolatile.
The example evenly samples and replaces the same fraction of each voxel,
preserving the remaining spatial differences. Evaporation is the measured
or imposed loss over the previous interval. Use smaller, more frequent
events for a gradual loss. A single operation can exchange the full fill.
Dry intervals and evaporating the entire remaining solution are unsupported.
Use `return_sample: true` with only a positive withdrawal to return
conditioned liquid to its original voxels. A coincident `plate_washes`
record can discard cells in either type of withdrawal.

Python accepts `Model(..., well_fluid=WellFluid(initial_ml=1, events=(... ,)))`
with `LiquidEvent` records using the same field names. `WellFluid.read` reads
the direct YAML mapping. A study can add `protocol.liquid_events` alongside
its fractional `exchanges`. The runner resolves the fraction against the
volume immediately before that operation. An addition must provide every
field in mM, including explicit zero concentrations. The study's existing
well-specific doses remain in nM. Do not schedule two events at one time.

All concentration-to-amount conversions use the committed voxel capacity.
No intracellular pool is rescaled. With `track_medium`, the per-substrate
rows of `medium_events.csv` repeat the same physical volumes in mL and
record field sums in native units immediately before and after the operation.
Count each volume change once. Each image carries the current mesh and
`well_fluid` volume, wet area, depth and completed event count. A checkpoint
preserves the amount and cursor and verifies them against the loaded plan.
Legacy field matrices have a mesh for each changing-volume image.

### Depth and gas transfer

Keep `domain.use_2D: true` for planar motion. Add `layers` to
`well_fluid` to resolve transport vertically. For the
[oxygen column in `records.column`](../tests/fixtures/wells/experiment.yaml) the initial depth
`domain.dz` is 2,000 µm and the field has 32 layers of 62.5 µm.
With multiple layers z = 0 is the support. Layer centers run from half
a layer above the support to half a layer below the top. A single
mixed layer retains the legacy centered mesh. The field spacing
follows the fill. A spatial initial CSV must use the full initial grid.

```yaml
well_fluid:
  initial_ml: 0.00002
  layers: 32
  events: []
  surface_gases:
    - {substrate: oxygen, equilibrium_mM: 0.2, velocity_um_per_min: 8}
```

These numbers are synthetic. Each `SurfaceGas` declares a field, an
equilibrium concentration in mM and a nonnegative transfer velocity in
µm/min. No gas source is implied by a field name. After physical
transfers, each exposed top voxel relaxes toward equilibrium by the
fraction `1 − exp(−velocity × dt / layer_thickness)`. The signed amount
actually exchanged is accumulated per column and gas in fmol. Snapshot
metadata `well_fluid.gas_net_fmol` sums these amounts over the well.
Negative totals describe net loss. Checkpoint replay preserves the
running totals. The reservoir is prescribed. Gas depletion in a sealed
headspace would require additional state.

Horizontal diffusion and decay use the existing sweeps. The vertical
sweep solves a no-flux backward Euler step with scale
`diffusivity × dt / layer_thickness²`. It reuses normalized Thomas
elimination and carries the rounding remainder from each equation to
its neighbor. A volume change maps the contents of each layer to the
same fractional depth, with uniform withdrawal and addition. It preserves
amounts under evaporation and recomputes vertical spacing and coefficients.
A localized inflow cannot be inferred from a uniformly distributed addition.

After diffusion, attached cells exchange with the bottom voxel.
A settling cell samples the layer containing its current clearance,
limited by the liquid surface. In height-resolved plate mechanics it
samples the centroid instead. The support-volume option instead
weights overlapping layers. All consumers of a voxel share that
voxel's finite amount. The uptake rate is still determined by the cell
model. The bottom layer is an average over a nonzero thickness. Test
convergence with respect to both layer count and step size before treating
it as a membrane measurement.

In Python use `WellFluid(initial_ml=..., events=(), layers=32,
surface_gases=(SurfaceGas(...),))`. For studies use
`protocol.mixing: depth_resolved`, `liquid_layers: 32` and
`protocol.surface_gases`. For one layer select `vertically_mixed`.
A dynamic-fill study can use its previous `gas_transfer` input only if
its interval is one diffusion step. Do not specify both gas sources.
The original fixed-volume, mixed legacy schedule retains its old cadence.

### Plate attachment and wash loss

Use `phenotype.plate_attachment` on every participating type, or
`PlateAttachment(...)` on the Python phenotype. All fields below are
required. Omission inherits the parent's settings, and an empty mapping
clears them. The [two-cell fixture in `records.attachment`](../tests/fixtures/wells/experiment.yaml)
uses synthetic coefficients and an independent tracer.

```yaml
plate_attachment:
  initial_gap_um: 50
  initially_attached: false
  settling_um_per_min: 5
  attachment_per_min: 0.08
  detachment_per_min: 0.01
  division: inherit
  death: release
```

A positive gap is clearance above the floor. Zero means surface contact.
Only a cell at zero gap can be attached. The optional plate state in a
mixed planar well leaves XY motion, volume and transport kinetics intact.
For imported or inserted cells the CSV columns `plate_gap_um` and
`plate_attached` (0 or 1) override the type. Gaps outside the medium,
negative speeds or rates and attached cells above the floor are invalid.

At each diffusion step a live cell settles at the specified velocity
until contact. Only the remaining time enters the binding calculation.
For attachment and detachment rates a and b, the transition probability
from unbound to attached over t minutes of contact is
a × (1 − exp(−(a+b)t))/(a+b). Substitute b for the prefactor a when
starting attached. With both rates zero the state is unchanged. This is
the exact endpoint distribution of a reversible two-state process. It
does not count intervening attachment events. A detached cell remains on
the floor. Zero attachment suppresses binding without preventing arrival.

Both daughters inherit clearance. `division: inherit` preserves attachment
and `division: release` unbinds both. At death `retain` freezes the state
and `release` also unbinds the cell. Relocation preserves the state.
Changing type preserves the physical state and switches subsequent rates.
Ingestion or fusion removes the target and keeps the actor's state
where the underlying model permits the interaction. Existing limits on
chemistry and lineage still apply. A checkpoint preserves the versioned
state and the diffusion clock. The three snapshot columns are
`plate_gap_um`, `plate_floor_contact` and `plate_attached`.

Add `plate_washes` at the root of native YAML and enable `track_lineage`.
The equivalent Python keyword accepts a list of `PlateWash` records.
In a study, use `protocol.plate_washes`. All three fractions are
probabilities per cell conditional on a physical withdrawal. They apply
once per wash, independent of the number of substrates.

```yaml
track_lineage: true
plate_washes:
  - {time: 30, remove_suspended: 1, remove_unbound: 0.5, remove_attached: 0}
```

Each time must match one positive withdrawal on every substrate, with
the same fraction and action. A wash cannot coincide with evaporation.
The pre-exchange frame comes first. Insertions are then applied, followed
by one retention decision per cell, removal, medium update and transport.
The lineage event `wash_loss` is timestamped at that boundary. A live
loss is distinct from death. Removed cells do not lyse into the bath.
`wash_cells.csv` lists all exposed IDs and generations. `wash_cargo.csv`
lists nonzero discarded membrane, chemical and DNA amounts in fmol.
Those amounts already enter the cumulative removal ledger. Reaction
extents are history and are excluded from cargo. Do not carry a pre-wash
image forward as a post-wash observation.

### Spreading and surface mechanics

[The two-cell input in `records.spreading`](../tests/fixtures/wells/experiment.yaml) declares a root
`plate_surface`, a `phenotype.plate_attachment` program and a
`phenotype.spreading` record. In Python use `PlateSurface` in `Model` or
`WellProtocol`, and `CellSpreading` with optional `BasalTraction` in
`Phenotype` or `cell.configure`. Surface and traction require each other.
Omit both to study area alone. An omitted spreading block inherits from
the parent definition. An empty mapping clears it in YAML.

During each diffusion step the opening attachment state determines the
target. For an attached cell area A approaches `target_area_um2` with
time constant `relaxation_min`. Clamp area and target between volume
divided by `maximum_height_um` and volume divided by `minimum_height_um`.
Then commit the attachment transition. Detachment resets tension and
either restores the spherical projection immediately (`round`) or
relaxes toward it (`relax`). A cell first binding at this boundary
can spread during the following interval. The measured initial or
inserted `plate_area_um2` in a positions CSV overrides `initial_area_um2`
and must respect the height interval. An immediately rounded detached
cell cannot take an area override.

The contact disk has radius √(A/π). Its mean height is V/A. This radius
drives the search reach, wall and pair forces, physical contact and
division displacement. Volume still determines the usual spherical
radius, chemical concentrations and membrane exchange. Projected nuclear
area still comes from nuclear volume. A change of area consumes no
material. This model cannot resolve a polar shape or individual bonds.

For a cell modulus E, support stiffness K (both kPa), strain e, ligand
density L and half density H (both sites/µm²), define the scalar force
target in pN as `1000 A e K/(1 + K/E) L/(L + H)`. This series elastic
approximation assumes comparable effective compliance lengths and a
saturable fraction of engaged sites. It represents total contractile load,
without adding a net horizontal force or estimating ATP cost.
`initial_pN` takes either a nonnegative load in pN or the keyword
`equilibrium`. The latter uses the seeded footprint area, attachment and
local coating fraction at the starting position. A supplied per-cell
`plate_traction_pN`, including zero, wins at seeding and scheduled insertion.
Detached cells have zero load. Integrate the lag toward the moving
target with the traction block's own `relaxation_min`. A reaction may use
`{source: basal_traction, units: pN, half: 5000, hill: 2, effect: activate}`
as a synthetic regulator. Chemistry sees the current force and the
previous completed mechanics sample of `membrane_contacts`. Snapshot
`touching_cells` in the analysis reconstructs contact at the saved
positions, which may have moved since that sample.

On division, `split` halves area and force per daughter. `round` starts
each daughter at its own spherical projection with zero force. The
attachment rule and height bounds still apply. Type conversion preserves
the physical state subject to new bounds and clears unavailable force.
On death contractility stops and the detachment shape rule applies.
Ingestion and fusion keep the actor's shape, subject to its new volume.
Relocation and versioned restart preserve both variables. Removal drops
them. Without spreading there is no state column or format change.
Inspect `plate_area_um2`, `plate_height_um`, `mechanical_radius_um` and
`plate_traction_pN` alongside `plate_attached` to distinguish projection
from actual basal contact.

### Patterned adhesion and starting load

Use a circular coating on the otherwise unchanged plate to vary where a
cell can form new attachments and transmit force. This numerical example
places the center at (50, −30) µm in the same coordinates as the cells.

```yaml
plate_surface:
  stiffness_kPa: 6
  ligand_sites_per_um2: 100
  coating_disk:
    center_x_um: 50
    center_y_um: -30
    radius_um: 100
    exterior_fraction: 0
```

Pass `CoatingDisk(center_x_um=50, center_y_um=-30, radius_um=100,
exterior_fraction=0)` to `PlateSurface(coating_disk=..., ...)` in Python.
The interior has the supplied density of sites. The exterior presents that
density over a fraction of its area between 0 and 1. A fraction of 1
reproduces a uniform surface. Omit the disk to disable pattern sampling.

The projected disk of each cell overlaps the coating by an area fraction
`q`. At the start of the diffusion step, multiply the binding rate and
the target traction by `q + (1 - q) * exterior_fraction`. The off-rate and
traction relaxation time are unchanged. This lets the cell retain past load
transiently. The new snapshot field `plate_coated_fraction` evaluates the
same geometry at the saved position. Attachment remains a separate state.
The pattern imposes no displacement constraint and leaves the independent
motility program unchanged. [An example](../examples/epithelial_mechanics/mdck_islands/README.md)
couples the resulting load to cell motion through exposed edges.

An optional `plate_traction_pN` in a named cell row, positions CSV or
`CellPlate` overrides the type's starting load, including an explicit zero.
It requires a traction program. Values must be nonnegative and only an
attached cell may carry a positive initial load. After seeding, the same
relaxation, division, clearance and checkpoint rules apply as for any
other initial load.

### Finite Voronoi cell sheets

The optional root `finite_voronoi` mapping adds an elastic force to planar
motion. See the [two-cell numerical example](../tests/fixtures/wells/experiment.yaml#finite_voronoi)
and the [MDCK study](../examples/epithelial_mechanics/mdck_islands/README.md).
Use `Model(finite_voronoi=FiniteVoronoi(...), ...)` in Python with the same
field names. Omit the mapping to retain the original mechanics. Supply
the first seven values. All later rows are optional.

| Setting | Meaning |
| --- | --- |
| `radius_um` | Positive maximum radial extent of the cell in µm. A shared edge can only exist between centers less than two radii apart. |
| `preferred_height_um` | Positive reference thickness in µm. Volume divided by this height sets the preferred area. |
| `area_modulus_pN_per_um3` | Nonnegative coefficient for squared deviation from preferred area. |
| `perimeter_modulus_pN_per_um` | Nonnegative coefficient for squared deviation from preferred perimeter. |
| `preferred_shape_index` | Positive ratio of preferred perimeter to square root of preferred area. |
| `drag_pN_min_per_um` | Positive translational drag per cell. A pN force divided by this coefficient gives µm/min. |
| `alignment_per_min` | Nonnegative rate at which active motility rotates toward the provisional movement direction. Zero disables alignment. |
| `edge_propulsion_fraction` | Fraction of the current basal load available to drive exposed edges, between 0 and 1. Omission or zero disables this coupling. Positive values require a plate surface and spreading traction. |
| `normal_drag_pN_min_per_um` | Nonnegative resistance to relative velocity along the line of centers at a shared interface. Zero or omission disables the solve. |
| `area_tension_pN_per_um` | Nonnegative passive cost per unit occupied area. Zero by default. It makes expansion of the sheet energetically costly even at the preferred cell area. |
| `basal_fibers` | Allocate a shared force budget to the free boundary, crawling and balanced contraction. Requires a plate with traction. |
| `anchorage` | Vary substrate drag with local packing and exposure. Omission retains uniform drag. |

Each center owns the part of its disk closer to it than to any other
participating center. A contacting pair shares a straight interface and
the exposed parts are circular arcs. Neighbor changes follow from the next
geometry calculation. This is a center-based approximation to an
[active finite Voronoi model](https://arxiv.org/abs/2303.08276). The
implementation uses a common support radius, a preferred area per cell
and a preferred perimeter. There is no independently moving junction or
stored boundary shape.

For optional relative drag, let `u` be the velocity from all other
contributions including motility, `z` the translational drag and `c` the
normal drag coefficient. A shared edge of length L, center distance d and
unit normal n contributes `c (L/d) n [n · (vᵢ − vⱼ)]` to the resistance on
cell i. Solve `z vᵢ + Σ resistanceᵢⱼ = z uᵢ` together for all mobile
cells. Immobile cells have zero velocity and supply a reaction. The
interface term dissipates power, preserves force and torque between
mobile partners and vanishes for rigid translation and rotation.
Friction along the edge remains unmodeled.

The implementation builds the symmetric contact operator from the current
sheet, computes motility once and solves by conjugate gradients on the
GPU before integration. It checks the actual relative residual against
10⁻⁷ for FP32 and 10⁻¹¹ for FP64. The graph and solver workspace are
temporary and rebuilt after any change of membership or geometry.
`sheet_step_velocity_um_min` stores the two horizontal components of
velocity history used by the integrator. At startup this history is zero.
The value at a saved step can differ from a velocity evaluated at the
new positions. The earlier generic velocity column keeps its prior meaning.

With basal fibers enabled, `sheet_substrate_reaction_pN` gives the two
horizontal components of the net force on the substrate for each movable,
attached cell at the saved positions. The snapshot calculation rebuilds
contacts and solves the same drag balance with the captured polarity.
It takes no simulation step. The force equals local drag times velocity
minus the crawling and edge drives. Balanced contractile pairs have zero
resultant and remain visible through their separate load columns.

This law is a central-force approximation motivated by
[internal dissipation in epithelial sheets](https://doi.org/10.1038/s41467-025-55820-2).
For a regular hexagonal tiling the three distinct edges per cell have
L/d = 1/√3 and cell area √3 d²/2. Under simple shear at rate g their
summed power per unit area is `c g²/4`. A Newtonian layer of thickness
h and shear viscosity η would dissipate `η h g²`, giving the conversion
`c = 4 η h` in that limit. This relation only motivates a sensitivity
case for disordered cells.

For volume V and preferred height h, let A₀ = V/h and P₀ = q₀√A₀. Each
cell contributes ½ Kₐ(A − A₀)² + ½ Kₚ(P − P₀)² + γA to the energy in pN µm.
The uniform tension γ acts on changes of total occupied area. It cancels on
an internal boundary that transfers area without changing the total.
The kernel computes all shapes first. Every center then receives the
negative derivative of total energy with respect to its position, including
both sides of every shared interface. Changing shape does not create or
consume volume. The existing disk repulsion, adhesion, pressure, contact
reports and division placement retain their definitions. Set the original
pair strengths to zero to isolate sheet elasticity. Check near-coincident
centers carefully. An arbitrarily small center separation can give an
ill-conditioned force. Coincident participating centers are invalid.

With edge drive enabled, the force on a live attached cell is the selected
fraction of its basal load multiplied by the integral of the outward normal
along its free arcs, divided by the perimeter. This bounds the drive by the
available load and cancels on a fully surrounded cell or an isolated disk.
The corresponding substrate force points in the opposite direction. This
is a hypothesis motivated by [edge polarization](https://pmc.ncbi.nlm.nih.gov/articles/PMC6753015/).
It has no preferred origin. A separate energy budget for locomotion is outside
this law. Drag acts on the combined sheet force. The optional
[alignment response](https://arxiv.org/abs/1706.01113) rotates the existing
motility vector through a fraction 1 − exp(−rate × dt) of its signed angular
error after the ordinary motility redraw and before integration. Speed is
preserved by rotation.

Snapshots reconstruct `sheet_area_um2`, `sheet_perimeter_um`,
`sheet_free_edge_um`, `sheet_neighbors`, `sheet_elastic_force_pN` and
`sheet_edge_drive_pN` at the saved positions. Both force columns have XY
components. The scalar `plate_traction_pN` remains the available contractile
load. Use a declared observation law to convert force to an areal traction.
The contact graph written by the original engine still uses disk reach.
The sheet readouts are derived, so no extra checkpoint columns are needed.
Restore with the same program and model inputs.

#### Basal force and drag

These optional blocks illustrate one set of synthetic inputs. Each block
requires every field shown. Python accepts `BasalFibers(...)` and
`SheetAnchorage(...)` as keyword arguments to `FiniteVoronoi`.

```yaml
basal_fibers:
  half_area_um2: 300
  area_hill: 2
  basal_fraction: 0.25
  polar_fraction: 0.15
  aligned_fraction: 1
anchorage:
  half_area_um2: 270
  area_hill: 6
  crowded_drag_ratio: 3
  edge_drag_ratio: 6
```

For each block, define H(A) = Aⁿ / (Aⁿ + Aₕⁿ). The exponent n is
`area_hill`, and Aₕ is `half_area_um2`. Both must be positive.
All fractions lie in [0, 1]. Both drag ratios are nonnegative.

- `basal_fibers` uses the cell's current Voronoi area. For basal fraction b,
  the recruited fraction is r = b + (1 − b) H(A). Multiplying r by the
  plate capacity gives the available force. The plate continues to own
  its relaxation, coating dependence and split at division. Recruitment
  reacts immediately to the current shape.
- The model reserves the edge fraction times the exposed fraction of
  perimeter before allocating any other force. Opposing arc normals can
  cancel. The crawling force along the preferred direction is the smaller
  of drag times preferred speed and `polar_fraction` of the unreserved
  force. The recorded `motility_vector` still holds the desired velocity.
  Omitting the fiber block restores the original uncapped motility.
- A fraction r times `aligned_fraction` of the remainder is available for
  opposing pulls along polarity. The rest is isotropic. If there is no
  preferred direction, all remaining load is isotropic. Equal opposing
  pulls have no net effect on center motion. The [MDCK comparison](../examples/epithelial_mechanics/mdck_islands/README.md)
  places them at separate points on the gel. The model does not track
  individual actin filaments or predict their assembly time.
- `anchorage` computes local mean area B from the cell itself and nearby
  cells. A neighbor at distance d less than 2R has weight
  (1 − d²/(4R²))². The self weight is 1. Let c and e denote
  `crowded_drag_ratio` and `edge_drag_ratio`, and f the exposed fraction
  of perimeter. The drag on the left side of the velocity equation becomes
  z (1 + c (1 − H(B))) (1 + e f). The force on the right retains the original
  coefficient z. This models resistance to sliding without adding an active
  force. It is a local approximation to substrate adhesion.

The fiber block adds `sheet_fiber_recruitment`, `sheet_edge_load_pN`,
`sheet_crawl_force_pN` (XY), `sheet_aligned_load_pN` and
`sheet_isotropic_load_pN`. The edge load, magnitude of the crawling force
and both balanced loads sum to the recruited force. Detached and dead
cells have no active load. Anchorage adds `sheet_local_area_um2` and
`sheet_drag_pN_min_per_um`. These columns are recomputed from the saved
state, including after division and restart.

An initial motile planar cell accepts `motility_angle_rad` in [0, 2π),
measured from +x toward +y. Its initial vector uses its final configured
migration speed, including any per-cell override. Thereafter normal redraws
and alignment apply. Omit the angle to preserve the original start.

Use one GPU, 2D, microns and minutes with 10 or 15 µm mechanics bins.
Ordered interactions, linked springs and height-resolved mechanics are
unsupported. With a plate, detached cells are excluded. Otherwise every
in-domain cell participates until removal. An immovable center constrains
its neighbors. Death disables propulsion, and an attached dead cell
continues to contribute elasticity as its volume changes. Recheck resolution,
force balance and changes in coverage after division or detachment.

### Height-resolved plate mechanics

Set `vertical_mobility` in every `plate_attachment`, or pass it to
`PlateAttachment`. Omission on all types preserves the planar model.
A value of zero enables height-dependent contact and exposure while
suppressing passive lift. A positive dimensionless value scales the
normal component of pair and spring velocity relative to lateral mobility.
A synthetic isotropic example is `vertical_mobility: 1`. Choose the ratio
from observed motion under load. Keep `use_2D: true` for the plate mesh.

Clearance is the distance between the floor and the bottom of the cell.
The physical centroid in `position[2]` is clearance plus
`plate_half_height_um`, measured upward from the floor. In this mode
the centroid replaces the planar zero in saved positions. Supply measured
clearance by CSV, independent of the planar grid coordinate. For a sphere
the half-height is its radius. For an upright ellipsoid with a circular
footprint it is 3V/(4A). The existing `plate_height_um` remains the
mean thickness V/A. Lateral projection bounds the neighbor search.
For two horizontal radii with sum R and half-heights with sum H,
the squared normalized distance is (Δx² + Δy²)/R² + Δz²/H².
This contact test is exact for equal aspect ratios and approximate for
unequal ones. Central pair forces use the physical line between centers.

At each mechanical update, free cells move by the scaled normal velocity
times the step duration. Bound cells stay on the plate. Vertical motion
uses a first-order update, with no carry-over across changes of attachment.
The floor and free surface are closed. Clip clearance to [0, max(0, depth
− 2h)] using local depth. A film thinner than the cell pins it to the floor.
Air exposure and capillary deformation are outside this model. Settling
and attachment still use the diffusion clock. Layered exchange samples the
centroid after settling and before passive movement. A configured support
box uses the same center. Its exchange volume and area laws stay unchanged.
Daughters inherit clearance and separate laterally. Rounding, growth and
division determine the next center from the new volume and projection.
The last contact geometry is checkpointed with tag `0x41584901` so a
restart can report the same neighbors before the next mechanical step.

### Live extrusion

To distinguish release by crowding from passive separation and death,
add this synthetic program under `plate_attachment`. It requires
`vertical_mobility` on all types. [The example in `records.extrusion`](../tests/fixtures/wells/experiment.yaml)
compares two neighboring cells with different responses and a distant cell.
Its large rates exercise near-certain outcomes. In Python pass
`LiveExtrusion(...)` as the `extrusion` argument to `PlateAttachment`.

```yaml
vertical_mobility: 1
extrusion:
  initiation_per_min: 1000
  pressure_half: 2
  hill: 2
  stroke_um: 25
  speed_um_per_min: 5
```

The instantaneous release rate of a live bound cell is
`initiation_per_min / (1 + (pressure_half / P)^hill)` for P > 0,
zero otherwise. P is the last completed relative pressure measurement
from pair overlap. Both P and `pressure_half` are dimensionless.
Constrained cells still sense overlap in a height-resolved well. Setting
`is_movable` to zero blocks passive motion. Prescribed settling and active
extrusion remain separate. Pressure starts at zero. The first contact sample affects the following
diffusion step. Use a step small relative to changes in binding and
crowding, and record the first pressure sample when comparing clocks.
Set `initiation_per_min: 0` or omit the block to disable this response.

After a cell reaches the floor, ordinary attachment and detachment compete
with initiation. With U and A the probabilities of being unbound and
attached, solve U′ = −aU + bA and A′ = aU − (b+k)A, where a, b and k are
the three rates. The remaining probability is a first release. A draw
from that distribution sets the event time. The cell detaches, uses the
configured rounding rule, and moves upward at the specified speed for
the specified stroke. Initiation can occur once per diffusion step.
When the stroke ends, the remaining interval is available for settling
and binding. The ceiling clips movement. Passive normal motion remains
independent. Neither motion deletes a cell. To sample a wash during
movement, inspect the gap at the start of the withdrawal.

A newly inserted cell starts with no stroke. Each daughter inherits the
remaining displacement in µm as a distance, with no new event. A change
of type switches subsequent speeds or cancels an unsupported stroke.
Death stops active movement. Relocation preserves the displacement and
removal retires it. Ingestion or fusion, where supported, keeps the
actor's stroke. With any active type, snapshots include
`extrusion_remaining_um` and checkpoints include section `0x45585401`.
With `track_lineage`, record each `live_extrusion` in `cell_fate.csv`
at initiation. `WellHistory` retains these times on the exact lifetime
and distinguishes a later `wash_loss` or `death_onset`.

[Induced epithelial crowding](https://www.nature.com/articles/nature10999)
motivates testing live release and channel inhibition separately.
This effective law represents the collective motion of an active
epithelium. It leaves channel opening, S1P signaling, neighboring
contractile forces and their ATP costs unresolved. The surrounding tissue
supplies the prescribed motion. No extra intracellular ATP or solute is
created. Estimate initiation against measured local packing, then measure
the path length and speed from axial tracks. Pressure is a proxy and the
example kinetics have no cell-line attribution.

### Extracellular buffer readout

Add top-level `buffer_model` to compute an equilibrium extracellular pH readout from an explicitly declared acid-equivalent concentration field. In Python use `BufferModel(acid_field=..., initial_ph=..., water_p_kw=..., components=[BufferComponent(...), ...])` with `Model(..., buffer_model=...)`; in YAML add the corresponding `buffer_model` block. `acid_field` must name an existing concentration field; `initial_ph` must be between zero and 14; `water_p_kw` must be positive; and there must be one to eight uniquely named components. A `closed` component requires positive `total_mM` and zero `co2_mM`; an `open_co2` component requires positive `co2_mM` and zero `total_mM`; every `pka` must be positive and at most 14. Invalid names, duplicate components, wrong kinds and nonfinite values are rejected at both Python and native entry points.

The readout follows the explicit weak-acid/base equilibrium approach (Michl, Park & Swietach 2019). For a closed component with total `T` and `pKa`, base is `B(pH) = T / (1 + 10^(pKa - pH))`. For an open CO2/HCO3− component with dissolved CO2 `C`, base is `B(pH) = C * 10^(pH - pKa)`. The proton balance for acid equivalents `A` (mM) and initial pH `pH0` is

`sum_i [B_i(pH0) - B_i(pH)] + 1000*(10^-pH - 10^-pH0) - 1000*(10^(pH - pKw) - 10^(pH0 - pKw)) = A`.

The solver returns `pH0` for `A = 0` and otherwise solves the balance on `[0, 14]`. Acid equivalents, component pKa/total/CO2 concentrations, water pKw and starting pH are explicit caller inputs and are never inferred from lactate.

Snapshots expose per-cell `extracellular_ph` (pH units) and rules can read `extracellular pH` (requires `buffer_model`). It is a transient readout recomputed during each transport step from the local acid field: seeded and scheduled-inserted cells start at `initial_ph`; new daughters and type-changed cells reset to `initial_ph`; relocation of a surviving cell preserves its readout; dead or out-of-domain cells report zero; checkpoint/restart preserves the column. Zero is the native unavailable/ineligible sentinel, not a chemical pH reading; new daughters at `initial_ph` have not yet been resampled by the next transport step. Disabled models allocate no column and reject pH rules. This is an equilibrium readout with explicit buffer and acid inputs.

Set `buffer_model.share_voxel_response: true` (Python `BufferModel(..., share_voxel_response=True)`) to evaluate the equilibrium once per occupied voxel on the GPU and scatter the same value to eligible cells in that voxel. Per-cell eligibility, zero/clearing of dead or out-of-domain entries, initial/daughter resets, type changes, relocation and checkpoint columns are unchanged. Default is false (original per-cell evaluation). This is an opt-in compute-sharing switch; it adds no kinetics or persistent state and is not a performance guarantee.

## Cell definitions

Set a unique `name` and nonnegative unique integer `ID` on each entry in `cell_definitions[]`. The first entry provides the default definition. Define parents before their children and use `parent_type` to name an explicit parent. Other types inherit from the default definition. In the table, phenotype paths are relative to one cell definition.

| YAML path | Support and effect |
| --- | --- |
| `phenotype.cycle.{code,name}` | Supports advanced Ki67 (`0`), basic Ki67 (`1`), basic flow cytometry (`2`), Live (`5`), separated flow cytometry (`6`), and cycling–quiescent (`7`). Legacy codes `3` and `4` use Live. Cell definitions inherit the advanced Ki67 default unless an ancestor or the definition supplies a cycle. |
| `phenotype.cycle.phase_transition_rates[].{start_index,end_index,fixed_duration,value}` | Supported for all standard cycles. `value` is a transition rate per unit time. |
| `phenotype.cycle.phase_durations[].{index,fixed_duration,value,erlang_stages}` | Use a duration in simulation time units. A duration overrides the transition rate for the same phase. See [phase timing](#phase-timing). |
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
| `phenotype.metabolism.share_voxel_response` | Optional GPU sharing switch (default false; Python `Metabolism(..., share_voxel_response=True)`). Groups legacy per-voxel membrane-solve cells only when type, hypoxia memory, volume and available membrane pool are bit-identical; distinct histories fall back to separate singleton evaluations, with a bounded 16-row lookup. No persistent state, column or checkpoint change. Mutually exclusive with `support_footprint`. |
| `phenotype.metabolism.support_footprint` | Optional opt-in (default false; Python `Metabolism(..., support_footprint=True)`) cell-volume support exchange for uptake and membrane columns. Replaces nearest-voxel exchange with a mesh-independent physical cube support equal to the cell volume, coarsened over the transport grid by exact overlap weights. Requires all cell types to enable it, a single CUDA device, and no `share_voxel_response`; release/oxidation/carbon-entry columns stay on the legacy per-voxel path. No persistent state, snapshot column or checkpoint change. |
| `phenotype.metabolism.membrane[].{substrate,kin,kout,initial_concentration,lysis_release_fraction,ingestion_transfer_fraction}` | Optional [reversible membrane exchange](#reversible-membrane-exchange) with an intracellular pool. `kin` and `kout` are membrane mass-transfer coefficients in micron/min. They must be positive except on `transport_only` pools, where either or both can be zero. The initial concentration is nonnegative mM; optional lysis release and ingestion transfer fractions are in [0,1] and default to zero. Available in Python as `MembraneExchange`. |
| `phenotype.metabolism.glycolysis` | Optional [product release](#glucose-dependent-lactate-release) based on one named uptake substrate, with explicit `glucose` and `lactate` field names and optional explicit `acid`/`acid_per_lactate` [release](#glycolytic-acid-equivalent-release). `hypoxic_uptake_factor` belongs on `uptake[]`; the old glycolysis key is rejected. |
| `phenotype.metabolism.biosynthesis.{stoichiometry[],maintenance[],requested_biomass_rate,volume_per_biomass_fmol}` | Optional [stoichiometric biosynthesis demand](#biosynthesis-and-growth-coupled-demand). Requires explicit precursor coefficients, maintenance demands and requested biomass production rate; optional positive `volume_per_biomass_fmol` enables [biomass-to-volume growth](#biomass-to-volume-growth); available in Python as `Biosynthesis`. |
| `phenotype.metabolism.oxidation.{substrate,oxygen,product,oxygen_per_substrate,product_per_substrate}` | Optional [oxygen-coupled intracellular oxidation](#oxygen-coupled-oxidation). Requires substrate uptake and membrane exchange, distinct oxygen/product fields and explicit stoichiometry; available in Python as `Oxidation`. |
| `phenotype.metabolism.carbon_entry.{species[],reactions[]}` | Optional [conserved carbon-entry network](#conserved-carbon-entry-network). Requires explicit carbon atom counts, carbon-balanced ordered reactions and uptake plus membrane exchange for every species; available in Python as `CarbonEntry`, `CarbonSpecies`, `CarbonReaction` and `CarbonTerm`. |
| `phenotype.metabolism.conversions[]` | Optional [substrate-to-product release](#substrate-conversions) for any uptake substrate and named product field. |
| `phenotype.metabolism.atp.{oxygen,lactate,p_to_o2,leak_weight,atp_linked_fraction,leak_fraction,glycolytic_atp_per_lactate}` | Optional [ATP production-rate accounting](#atp-production-rate-accounting). Requires oxygen uptake and lactate release, finite positive P:O2 and finite fractions between zero and one whose linked+leak sum is at most one; reports rates only. Available in Python as `ATPAccounting`. |
| `phenotype.growth.{nutrient,crowding,biomass}` | Optional [cycle-entry gates](#biomass-production-cycle-entry-gate). `nutrient` uses `MinimumSupply` (substrate concentration/uptake), `crowding` uses `PressureInhibition`, and `biomass` uses `MinimumBiomass` over the existing `biomass_produced` readout with required `half_response` and positive `power`. |
| `phenotype.cell_interactions.{dead_phagocytosis_rate,apoptotic_phagocytosis_rate,necrotic_phagocytosis_rate}` | Supported. The general dead-cell rate supplies defaults for apoptosis and necrosis. Explicit category rates override it. |
| `phenotype.cell_interactions.{live_phagocytosis_rates,attack_rates,fusion_rates}[].{name,value}` | Supported. Sets the per-target rates by cell type name. |
| `phenotype.cell_interactions.{attack_damage_rate,attack_duration}` | Supported. Controls damage dealt over an attack and expected attack duration. |
| `phenotype.cell_integrity.{damage_rate,damage_repair_rate}` | Supported. Controls the cell's own damage accumulation and repair. |
| `phenotype.cell_transformations.transformation_rates[].{name,value}` | Supported. Sets the rate of transformation to each named cell type. |
| `custom_data.<name>.{value,units,conserved}` | Limited to a common layout across cell types. A value can be a scalar or a comma-separated vector. For example, the upstream `custom_data.sample` is a model-defined field. Conserved quantities split on division. |

### Saturable uptake

Each entry binds one existing substrate to one Michaelis–Menten curve. Use `min` for time, `micron` for distance and `mM` or `uM` for concentration. Supply a positive `max_rate` in fmol/cell/min and a positive `half_saturation` in the field's concentration units. A field in mmHg needs a separate conversion to dissolved concentration before use. See the [metabolism examples](../examples/metabolism/README.md) for Python and YAML usage; all substrate names and kinetic values are caller inputs.

At each diffusion step, ordinary secretion, linear uptake and export run first. For a local concentration `C`, a living cell requests `max_rate × C / (half_saturation + C)`. All cells requesting that nutrient in the same voxel see the same concentration. If their combined demand over the step exceeds the available amount, each receives the same fraction of its request. A positive `hypoxic_uptake_factor`, defaulting to one, scales `max_rate` linearly as the cell's `phenotype.adaptation` memory rises from zero to one. It requires a configured adaptation response; uptake is the single owner of this multiplier. Metabolic release follows all uptake, then fixed faces replenish the medium. Check sensitivity to `dt_diffusion` when depletion is fast.

An omitted block inherits the parent's kinetics. Supplying `metabolism` replaces the uptake collection and any inherited glycolysis settings together. Use `uptake: []` or `Metabolism()` to clear both. For a given cell type and substrate, leave the linear `uptake_rate` at zero and omit linear uptake overrides from CSVs, distributions and rules. Other cell types can use linear uptake on the same field.

Both snapshot layouts expose `metabolic_uptake_<substrate>` in fmol/min for each active nutrient. The value is the last realized rate. It starts at zero for new cells, including daughters. At the next exchange a dead or out-of-domain cell reports zero. Internalized amounts, when enabled, include this exchange in the existing field concentration times voxel volume units. These amounts track net exchange and say nothing about downstream reactions.

### Reversible membrane exchange

Add `membrane` alongside `uptake` when a substrate should enter and leave a living cell through a reversible membrane compartment instead of disappearing directly from the medium. In Python use `Metabolism(uptake=[...], membrane=[MembraneExchange(substrate="glucose", kin=..., kout=..., initial_concentration=0)])`; in YAML add `membrane` entries with those keys. The substrate must have an uptake curve, which supplies the intracellular Michaelis–Menten consumption maximum and half-saturation (including its optional hypoxia factor). `kin` and `kout` must be positive and finite, `initial_concentration` nonnegative and finite, and each substrate can appear only once. `lysis_release_fraction` and `ingestion_transfer_fraction` default to zero; set them explicitly when that transfer should occur (an explicit nonzero value replaces the former implicit ingestion default of one).

For a cell of volume `V` in cubic microns, surface scaling is `V^(2/3)`; the membrane molar rate in fmol/min is

`U = 1e-3 × V^(2/3) × (kin × C_out - kout × C_in)`,

with both concentrations in mM and `kin`/`kout` in micron/min (Mao et al. 2018 S1 Eq. S8). The pool amount in fmol is `A_in = C_in × V × 1e-3`. Within a diffusion step the engine solves the coupled backward-Euler exchange, intracellular consumption `max_rate × C_in / (half_saturation + C_in)`, and shared external concentration for each voxel; this preserves nonnegativity and mass balance when supply is finite and stays stable for fast membrane rates. Net membrane exchange can be inward or outward. Other cell types using direct uptake on the same field are included in the same voxel balance, and living cells sharing a voxel see one post-exchange concentration. The cell's current volume sets pool capacity, so division preserves concentration by splitting the pool with the volume. Initialization uses the configured concentration and current volume; ingestion transfers the ingesting cell type's explicitly configured `ingestion_transfer_fraction` (default zero) of the target pool and discards the remainder; checkpoint/restart preserves it; type changes keep the existing contents.

Snapshots add `metabolic_consumption_<substrate>` (realized intracellular consumption, fmol/min) and `intracellular_<substrate>` (pool concentration, mM) alongside the existing `metabolic_uptake_<substrate>` (now net membrane exchange, signed fmol/min). Glycolysis and conversion pathways whose source substrate uses membrane exchange release product from realized intracellular consumption rather than net import, avoiding double counting while the pool fills or exports. Rules can read `metabolic consumption of <substrate>` and `intracellular concentration of <substrate>`; these require a matching membrane entry. Leaving `membrane` empty preserves the original direct extracellular uptake path.

An optional `lysis_release_fraction`, defaulting to zero, controls release of the intracellular membrane pool on death: at the next diffusion exchange after lysis-phase entry (for example the standard necrosis `necrolysed` phase), or immediately before apoptotic/other removal if no lysis phase occurred, the configured fraction of the remaining pool is added to the containing voxel (fmol pool amount × fraction × concentration per fmol); the rest of that substrate's pool is discarded and the pool is set to zero so release cannot repeat. A zero fraction preserves the previous behavior and leaves the pool unchanged until removal. `fraction_released_at_death` in snapshots reports the configured lysis fraction for each membrane substrate and zero elsewhere, while `fraction_transferred_when_ingested` reports the configured ingestion transfer fraction (zero when no membrane entry is configured). These mechanisms apply to the membrane intracellular pool, not to the net-exchange `internalized_total_substrates` tracker.

**Numerical migration.** The membrane solver now commits a positive net
gain as rate × step in fmol. A zero net flux preserves the stored amount
exactly. For a loss the solver uses the positive implicit root times the
same capacity as the uptake calculation. Oxidation stores its remaining
amount directly. These corrections can change low-order digits in prior
runs, especially after many FP32 steps. No input conversion is required.

For a `transport_only` membrane in a single voxel, use `carriers` to
name independently tunable reversible carriers on the same mM substrate.

```yaml
membrane:
  - substrate: drug
    transport_only: true
    kin: 0
    kout: 0
    carriers:
      primary: {capacity_fmol_per_min: 0.0002, half_mM: 0.0001}
      secondary: {capacity_fmol_per_min: 0.0001, half_mM: 0.0002}
```

In Python pass `carriers={"primary": ReversibleCarrier(...), ...}` to
`MembraneExchange`. The singular `carrier` remains valid for existing
inputs. Choose one form per membrane. Each carrier can specify its own
`competitor` field and `competitor_half_mM`. Set a carrier’s capacity to zero
to disable it. The carriers share one intracellular concentration and one
voxel supply. Snapshots report total signed membrane flux for the substrate.
The [paired controls](../examples/flat_well/profiles/pilot/experiment.yaml#carrier-controls)
exercise the synthetic secondary carrier independently.

### Cell-volume support exchange (`support_footprint`)

`phenotype.metabolism.support_footprint: true` (Python `Metabolism(..., support_footprint=True)`) opts into a mesh-independent cell-sized exchange support for uptake and membrane exchange columns. The physical support is an axis-aligned cube with volume equal to the current `cell.total_volume`, centered at the cell position; it is fixed independently of the transport mesh and clipped to the domain. Exact separable overlap fractions coarsen that support over the transport voxels. The cell samples a support-weighted external concentration and uses the existing backward-Euler membrane/direct-uptake equations; for a single support the field response uses `P = sum_v w_v^2 * concentration_per_fmol_v`. Positive requested demands are accumulated per voxel, each voxel is limited once by its available amount (subtracting the limited positive demand from the original supply and setting the exhausted residual to exactly zero), and cell fluxes are scaled consistently. Outward (negative) membrane fluxes are deposited conservatively in cell finalize; internal pool, net flux and intracellular consumption are reconstructed consistently from the realized total flux, so reversible transport is not post-hoc clipped. Idle/no-uptake neighbors, storage-only membranes and mixed direct/membrane types are handled per cell; stale uptake/consumption columns are cleared for ineligible/dead cells before releases can read them.

Defaults are unchanged. `support_footprint` requires all cell types to enable it, is validated against multi-device runs (single CUDA device only), and cannot be combined with `phenotype.metabolism.share_voxel_response` (the legacy accelerated per-voxel grouping would be bypassed; the pair is rejected rather than silently ignored). `buffer_model.share_voxel_response`, which owns the separate pH readout, is not this switch; the support path is distinct from legacy same-voxel sharing. Release, secretion, oxidation and carbon-entry columns currently remain on the legacy per-voxel path. Single-cell support is inherently an implicit support-average exchange; cells sharing overlapping supports are solved from independent implicit requests with conservative voxel allocation, so a small integration-order difference from a fully joint voxel solve remains and is reported separately from the mesh geometry error. The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check overlap weights and the implicit uptake budget. The [Python API tests](../tests/python/api/test_support_exchange_api.py) check configuration.

### Glucose-dependent lactate release

Set `Metabolism(glycolysis=Glycolysis(glucose=..., lactate=..., lactate_per_glucose=...), uptake=[...])` in Python or add a `glycolysis` block alongside `uptake` in YAML. Both `glucose` and `lactate` must explicitly name distinct existing concentration fields; no field names are assumed. The source field must have an uptake curve. Release in fmol/min equals realized source uptake times `lactate_per_glucose`, a required caller input in [0,2] inclusive fmol product per fmol source; the same bound applies to `hypoxic_lactate_per_glucose`. This is structural accounting for the named single-glucose glycolysis law (one glucose yields at most two lactates), not a prespecified biological rate; use `conversions` for arbitrary nonnegative substrate-to-product ratios. The old `glycolysis.hypoxic_uptake_factor` key is rejected: move it to the glucose `uptake[]` entry. The calculation models immediate export and omits stored carbon, other fuels, ATP and pH.

For an oxygen response, configure `phenotype.adaptation` with a separate oxygen field, `threshold` in field units, positive `induction_time` and `recovery_time` in minutes, and optional `initial` memory from zero to one. Below threshold the memory approaches one exponentially. At or above threshold it decays toward zero. Each exchange uses memory at the start of that step. The source uptake maximum scales through `uptake[].hypoxic_uptake_factor` (default one, inert), and the product yield interpolates linearly to the optional `hypoxic_lactate_per_glucose` (defaults to the baseline yield).

Read `metabolic_release_<substrate>` in either snapshot layout or use `metabolic release of lactate` in a rule on the producing type. The value is the last release rate in fmol/min, before other processes change the field. Cells can consume the released lactate from the next diffusion step onward. Internalized substrate tracking subtracts export, so a net producer can have a negative balance.

### Glycolytic acid-equivalent release

`glycolysis` accepts optional `acid` and `acid_per_lactate` keys, or `Glycolysis(..., acid="acid", acid_per_lactate=...)` in Python. Both keys are required together; `acid` must name an existing concentration field distinct from glucose and lactate, and `acid_per_lactate` must be finite and positive (acid equivalents per mole lactate). For monoprotic lactic acid near physiological pH the explicit stoichiometric value is 1.0, but the coefficient is a required caller input rather than inferred from lactate or pH. The acid release product is computed by the same shared release kernel from the same realized glucose source column as lactate, with normal yield `lactate_per_glucose * acid_per_lactate` and hypoxic yield `hypoxic_lactate_per_glucose * acid_per_lactate` interpolated by hypoxia memory; this keeps `acid release = lactate release * acid_per_lactate` each step and preserves the existing release-column budget and snapshot/rule lifecycle. The acid product conflicts with another release of the same field for that cell type, including a conversion or oxidation product. Leaving the keys out preserves the existing lactate-only behavior and creates no acid release column; pH is still read from the explicit acid field and declared buffer composition, never from lactate alone.

The [native metabolism tests](../tests/cpp/test_metabolism.cpp) exercise yield interpolation and hypoxic memory. The [Python API tests](../tests/python/api/test_glycolysis_acid_api.py) check typed inputs and YAML round-tripping.

### ATP production-rate accounting

Add `atp` alongside `uptake` (and `glycolysis`/`conversions`) to report oxidative and glycolytic ATP production rates from already-realized fluxes. In Python use `ATPAccounting(oxygen=..., lactate=..., p_to_o2=..., leak_weight=..., atp_linked_fraction=..., leak_fraction=..., glycolytic_atp_per_lactate=...)`; in YAML add the corresponding `metabolism.atp` block. All numeric coefficients are required when the block is enabled and have no implicit fallback. `oxygen` must have an uptake curve and `lactate` must be a configured release product for that cell type, and the two fields must differ.

The accounting follows the production-rate form of Desousa et al. 2023 Eqs. 2–4. Let `O_total` be the realized oxygen uptake rate (fmol O2/cell/min), partitioned explicitly as `O_ATP = atp_linked_fraction * O_total`, `O_leak = leak_fraction * O_total`, and `O_unassigned = O_total - O_ATP - O_leak` (unassigned oxygen). Then

`ATP_oxidative = p_to_o2 * (O_ATP + leak_weight * O_leak)`

and, with `L_release` the realized lactate release rate in fmol/cell/min,

`ATP_glycolytic = glycolytic_atp_per_lactate * L_release`.

All coefficients (`p_to_o2`, `leak_weight`, oxygen partition fractions and `glycolytic_atp_per_lactate`) are caller inputs. Snapshots expose `atp_oxidative`, `atp_glycolytic`, `atp_total`, `oxygen_atp_linked`, `oxygen_leak`, and `oxygen_unassigned` in fmol/min (rate units; no ATP pool or concentration state is created). Rates start at zero for new cells, clear for dead/out-of-domain cells, and restart with cell state. Rules can read `oxidative ATP production`, `glycolytic ATP production`, and `total ATP production`; they require an ATP accounting block.

### Biosynthesis and growth-coupled demand

Add `biosynthesis` alongside `uptake` to allocate realized substrate supply to maintenance and biomass synthesis. In Python use `Biosynthesis(stoichiometry=[BiomassStoichiometry(...)], maintenance=[MaintenanceDemand(...)], requested_biomass_rate=...)`; in YAML add the corresponding `metabolism.biosynthesis` block. All three keys are required when the block is enabled. `stoichiometry[]` entries require a unique `substrate` with configured uptake and a finite positive `coefficient` in fmol substrate per fmol biomass. `maintenance[]` entries require a unique `substrate` with configured uptake and a finite nonnegative `rate` in fmol substrate/cell/min. `requested_biomass_rate` is finite and nonnegative in fmol biomass/cell/min. Duplicate substrates, unknown substrates, missing keys, negative/nonfinite values and unknown keys are rejected.

For each cell, the realizable supply of each configured substrate is the realized membrane intracellular consumption when membrane exchange is configured for that substrate, otherwise the realized uptake rate (fmol/cell/min). The allocation pays every maintenance demand first. If any maintenance demand cannot be met, biomass production is zero for that step. Otherwise actual biomass production is the minimum of `requested_biomass_rate` and `remaining_supply_s / coefficient_s` over all biomass precursors, so the least-supplied precursor limits growth; excess supply remains unallocated and no hidden substrate sink is created. The per-substrate identity is `supplied = maintenance + biomass demand + unallocated`; the engine does not add or remove extracellular field mass for this readout. This is an explicit allocation of already-realized uptake, not an additional uptake law; configured uptake curves must carry the total nutrient supply.

Snapshots expose per-cell `biomass_produced` (fmol/cell/min), `biomass_maintenance_satisfied` (0 or 1), and `biomass_maintenance_shortfall` (summed fmol substrate/cell/min). Rules can read `biomass production` (fmol biomass/cell/min); it requires a biosynthesis block on that cell type. These are transient per-step outputs: seeded/inserted and type-changed cells plus new daughters start at zero, relocation preserves a surviving cell's values, dead/out-of-domain cells clear to zero, and checkpoint/restart preserves the columns. Disabled models allocate no columns and reject the rule input. The coefficients and requested rate are required caller inputs with no implicit composition or rate.

### Biomass-to-volume growth

`metabolism.biosynthesis.volume_per_biomass_fmol` (Python `Biosynthesis(..., volume_per_biomass_fmol=...)`) is an optional finite positive coefficient in cubic microns per fmol biomass. When present, each phenotype step adds `biomass_produced * volume_per_biomass_fmol * dt` to live-cell volume after the existing volume-rate update. The increment preserves the cell's current fluid fraction by allocating that fraction to fluid and the remainder to cytoplasmic solid; nuclear volume and nuclear fluid remain unchanged, and total volume, radius and surface area are recomputed from the same sphere geometry. Zero or omitted coefficient preserves existing behavior with no new persistent column or checkpoint field; the existing volume columns/checkpoint carry the result, and division splits the enlarged volume normally. The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check the volume increment and allocation. The [Python API tests](../tests/python/api/test_biomass_volume_api.py) check configuration. The coefficient is always required from the caller when active.

### Biomass-production cycle-entry gate

`phenotype.growth` can combine explicit nutrient (`MinimumSupply`), crowding (`PressureInhibition`) and biomass-production (`MinimumBiomass(half_response=..., power=...)`) response curves. Each factor multiplies the first-live-phase exit rate from the cycle configuration: the nutrient factor increases from zero at no substrate toward one, the crowding factor contributes `1 - pressure^power/(half^power + pressure^power)`, and the biomass factor contributes `biomass_produced^power/(half^power + biomass_produced^power)` with zero at zero biomass. `biomass` requires a configured `metabolism.biosynthesis` block on that cell type because it consumes the existing `biomass_produced` readout in fmol/cell/min; no new persistent cell column or checkpoint field is added. Growth control continues to require a single stochastic exit from the first live phase, rejects collision with a cycle-entry rule, and multiplies any cycle-entry rule multiplier only after the gate; disabled or omitted gates preserve the baseline exit rate.

The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check the Hill response. The [Python API tests](../tests/python/api/test_biomass_growth_api.py) check growth settings.

### Reversible lactate exchange and oxidation

No new metabolism key is required: a cell can import and export lactate by combining `uptake` for the lactate field, a `membrane` entry for lactate with explicit `kin` and `kout`, and optionally a `conversions` entry from lactate to an oxidized product. A negative signed `metabolic_uptake_<substrate>` is net membrane export; `metabolic_consumption_<substrate>` reports intracellular consumption, and a conversion with a membrane-transported substrate uses that consumption as its release source. Glycolytic lactate release remains a separate positive `metabolic_release_lactate` flux and is added to the field after membrane exchange in the same step.

Explicit transport and oxidation inputs are required. The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check reversible membrane transport and conservation.

### Oxygen-coupled oxidation

Add `oxidation` to allocate a membrane-stored substrate between intracellular Michaelis-Menten oxidation and an explicit oxygen supply. In Python use `Oxidation(substrate=..., oxygen=..., product=..., oxygen_per_substrate=..., product_per_substrate=...)`; in YAML add the corresponding `metabolism.oxidation` block. All five keys are required. The substrate must have both `uptake` (whose `max_rate`/`half_saturation` are the intracellular oxidation capacity) and `membrane` exchange; substrate, oxygen and product must name distinct fields; oxygen must consume a nonnegative finite stoichiometric amount per oxidized substrate, product yield is finite and nonnegative, and the product must not conflict with another release product for that cell type.

When enabled, the substrate's membrane exchange becomes storage-only (no simultaneous intracellular consumption) so the intracellular pool can accumulate or reverse-export. After uptake exchange in each step, the oxidation phase removes oxygen directly from the available extracellular oxygen field and substrate from the intracellular pool, limited by the Michaelis-Menten request, available intracellular amount, and available oxygen (`oxygen_used = oxidized * oxygen_per_substrate`). Product release uses the existing release column (`oxidized * product_per_substrate`), and oxidized substrate writes the existing `metabolic_consumption_<substrate>` column. Shared voxel oxygen is consumed in cell-slot order after other uptake exchange. Existing `intracellular_<substrate>`, membrane flux, release and lifecycle/checkpoint handling remain the storage/flux owners; no new persistent cell column is created. Disabled models keep the original membrane-consumption and conversion behavior. The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check that either oxygen or intracellular supply can limit oxidation.

### Conserved carbon-entry network

Add `carbon_entry` alongside `uptake` and `membrane` to transform explicit intracellular membrane pools through an ordered, carbon-balanced reaction network for anaplerosis or stored-carbon allocation. In Python use `CarbonEntry(species=[CarbonSpecies(...), ...], reactions=[CarbonReaction(...), ...])` with `CarbonTerm` inputs/outputs. In YAML add `metabolism.carbon_entry.species[]` entries with unique `substrate` names and positive integer `carbon_atoms`, plus `reactions[]` entries with a unique nonempty `name`, nonempty `inputs` and `outputs` lists of `{substrate, coefficient}` terms, and finite nonnegative `requested_rate` in fmol/cell/min. Every reaction must have unique species within each side, no species appearing on both sides, and exact carbon closure within a relative tolerance of `1e-9`; every referenced species must be declared and have both configured `uptake` and `membrane` exchange. Missing keys, unknown fields, duplicate species/reactions, nonpositive coefficients or atom counts, and unbalanced reactions are rejected.

After membrane exchange in each diffusion step, live cells process reactions in declared order. Each reaction is capped by `requested_rate * dt` and by available input pool amounts divided by their coefficients, consumes its inputs from the existing `intracellular` membrane amounts, and adds products to those amounts before the next reaction. The reaction coefficients conserve carbon. The engine leaves unconsumed inputs in their pools. The carbon-entry phase runs before oxygen-coupled oxidation so a newly produced oxidation substrate can be consumed in the same step. Existing `intracellular_<substrate>` snapshot columns, membrane flux/release owners, division partitioning, relocation, ingestion/lysis handling, and checkpoint order remain unchanged; carbon-entry reaction rates are transient and add no persistent cell column. Disabled models keep original behavior. The [native metabolism tests](../tests/cpp/test_metabolism.cpp) check stoichiometry, ordered reactions and pool limits. The [Python API tests](../tests/python/api/test_carbon_entry_api.py) check typed inputs and YAML round-tripping.

### Substrate conversions

Add `conversions` alongside `uptake` when a product should be released in proportion to a different uptake substrate. In Python use `Conversion(substrate=..., product=..., yield_per_uptake=...)`; in YAML add entries with those keys and optional `hypoxic_yield_per_uptake`. Both substrate and product must name existing concentration fields and the substrate must have an uptake curve. `yield_per_uptake` is the released product in fmol per fmol of realized substrate uptake and must be finite and nonnegative. The optional `hypoxic_yield_per_uptake` defaults to the normal yield and interpolates linearly with `phenotype.adaptation` memory; it requires a configured hypoxia response with oxygen distinct from the conversion substrate and product. Each cell type may have at most one release pathway per product, including `glycolysis`. Like glycolysis, release follows all uptake in the same step and is exposed as `metabolic_release_<product>`. The calculation is an effective stoichiometric conversion; it does not impose carbon or nitrogen conservation or represent intracellular intermediates.

## Phase timing

Use `fixed_duration: true` for a fixed delay. Without a fixed delay the
legacy stochastic model uses `rate * dt` per update. To model a delay with
variation, supply the mean duration and a positive integer `erlang_stages`
from 1 to 255. More stages reduce the spread at the same mean. The
coefficient of variation is the inverse square root of the stage count.

```yaml
phase_durations:
  - {index: 0, value: 600, erlang_stages: 4}
  - {index: 1, value: 120, fixed_duration: true}
```

The Python equivalent for the first entry is
`PhaseDuration(index=0, duration=600, erlang_stages=4)`. Omitting both
options keeps the existing defaults. Typed Python durations are fixed
and direct YAML durations are stochastic. A fixed delay cannot also
specify stages. A child that repeats its parent's cycle model now inherits
the timing mode along with the rate at each unchanged transition. Earlier
versions could restore the standard timing mode. A replacement rate or
duration clears inherited stages unless the replacement duration supplies
its own count.

For a constant rate, the chance of exit is conditional on the elapsed
phase time. The engine uses the Erlang survival ratio over the update,
including for a cell seeded partway through the phase. A single stage
gives exact exponential survival. Exits are recorded at update boundaries.
Use a phenotype step short enough to resolve the phase. A changed rate
is applied at the current phase age. The clock keeps aging during an
arrest and a blocked transition cannot fire. A phase change resets the
clock. Only the existing elapsed time is stored per cell and in checkpoints.
The stages describe timing variability. They have no individual biochemical
state or reporter signal.

## Intracellular chemistry and replication

See [multigeneration controls](https://github.com/matthewpeterkort/PhysiCell/blob/6ca0c00283f21e5cfae37bb5a86da31f2736dca3/examples/flat_well/multigeneration.yaml)
for generation-specific synthesis, grouped partition, finite origin loading,
a checkpoint after S phase, and time-resolved transition readouts.

`phenotype.intracellular_chemistry` defines an optional network on a cell type.
Use `IntracellularChemistry`, `IntracellularSpecies`, `IntracellularReaction`,
`ReactionRegulator`, `DNADamage`, `MolecularCheckpoint` and `Replication` in
Python. Use minutes and microns. Omitting this block inherits the parent's
network. Use `intracellular_chemistry: {species: []}` or
`IntracellularChemistry(species=[])` to clear it. Supplying a new network
replaces all of its settings together.

| Setting | Meaning |
| --- | --- |
| `species[].name` | Name used in reaction and replication references. Names must be unique within the cell type. |
| `species[].initial_fmol` | Starting amount of an internal pool. |
| `species[].compartment` | Optional `cell`, `nucleus` or `cytoplasm` for local concentration reads. Leave membrane aliases unqualified. |
| `species[].substrate` | An alternative to `initial_fmol` that aliases the amount owned by an existing membrane exchange entry. Set `metabolism.membrane[].transport_only: true` for compounds without a legacy consumption law. |
| `species[].inventory` | Map from conserved quantity to positive stoichiometric weight. |
| `reactions[].reactants` and `products` | Maps from species name to positive coefficient per fmol of reaction extent. |
| `reactions[].law` | `constant` and `saturation` use a maximum rate in fmol/min. `first_order` uses a rate in 1/min. `mass_action` uses a coefficient in 1/(mM min) for two partners, including two copies of one species. |
| `reactions[].law: permeation` | Directional transfer between nucleus and cytoplasm. Set `rate` in µm/min and `area_um2` in µm². Each side must contain one unit of the same conserved inventory. The source is the driver. |
| `reactions[].law: enzyme` | A named internal `catalyst` multiplies turnover `rate` in 1/min. A consumed `driver` supplies the concentration in `C / (half_mM + C)`. The enzyme amount is read before competing reactions commit. Declare consumed cofactors in `reactants`. |
| `reactions[].driver` and `half_mM` | First-order and saturation laws require a driver. Saturation also requires a positive half-saturation concentration. |
| `reactions[].inhibitor` and `inhibition_half_mM` | Divide the reaction rate by `1 + [inhibitor] / inhibition_half_mM`. Stoichiometry determines any consumption. |
| `reactions[].external` | Permit a declared source or sink across the network boundary. Closed reactions preserve every declared inventory. |
| `reactions[].regulators` | Multiply the base rate by every specified activating or inhibiting response. |
| `reactions[].phase` | Restrict the reaction to one zero-based live phase. |
| `reactions[].cycle_state` | Restrict the reaction to `quiescent` or `cycling` cells. Requires a molecular checkpoint. A quiescent reaction can only run in the checkpoint phase. |
| `substeps` | Equal reaction and replication updates per diffusion step. |
| `record_fluxes` | Capture the realized reaction rate across the latest diffusion step and cumulative extent. |

**Compartment example.** The [`records.compartments` input](../tests/fixtures/wells/experiment.yaml) uses 0.001 fmol in 100 µm³ of nucleus. Its concentration is 0.010 mM. With 200 µm³ it is 0.005 mM. Internal amounts remain in fmol. Set explicit total and nuclear volumes with `0 < nuclear < total`. Cytoplasmic volume is their current difference. Unqualified pools retain whole-cell concentration. Mass-action partners must use the same measure. Regulators, saturation, inhibition and the molecular entry checkpoint read the selected volume.

For a directional transfer, the requested amount in a substep is `rate × area_um2 × source_fmol × dt_min / source_volume_um3`. Supply one reaction per direction, with a fixed interface area per cell. Supply limits apply before product credit. Reducing the timestep or increasing substeps improves resolution for fast transfers. A zero permeability disables that direction. This setting does not rescale the extracellular membrane solver.

**Optional output selection.** With `record_fluxes: true`, omitting `save.full_data.flux_columns` preserves the original matrices. For compact snapshots, an empty list saves the resident sums alone. A list like `[chemical_rate_cancer.readout]` also saves the specified per-cell columns. Use the same key in `model.settings`. With `observation.flux_output: well`, the study derives the list from the requested cell, transition, reporter, withdrawal and summary columns and writes `resident_fluxes.csv`. The default is `all`.

Snapshot schema 5 stores both sums per channel under `resident_flux_totals`. `Snapshot.flux_totals()` reads the totals or computes them from earlier complete frames. The rate is the last chemistry step in fmol/min. The extent is accumulated in fmol and partitioned on division. Removed amounts and extents stay separate. Individual values omitted at capture cannot be recovered. This setting affects output only.

The removal ledger accumulates in double precision even in FP32 builds. FP32 checkpoints with removal totals now mark that column with `0x524d5601`. The new reader can widen an older FP32 ledger, preserving its original rounding. Earlier FP32 executables cannot resume a new checkpoint containing this section. FP64 layout is unchanged.

`division_partition` is an optional list of named internal-pool rules. A
`fixed_fraction` rule keeps the configured fraction for one random sister and
gives the other the remainder. An `empirical` rule has a `shares` list of
joint rows, each mapping every pool in the rule to a fraction in [0,1]. The
engine samples one row per birth, so measured covariation between pools is
preserved. For example:

```yaml
division_partition:
  - name: paired_message
    pools: [CCND1_mRNA, p21]
    mode: empirical
    shares:
      - {CCND1_mRNA: 0.6, p21: 0.4}
      - {CCND1_mRNA: 0.3, p21: 0.7}
```

`mode: binomial` accepts exactly one freely mixed, independent pool with an
integral initial molecule count (`initial_fmol * 602214076`) and integral
inventory weights. No continuous reaction may read or change the pool, and it
cannot belong to replication, protein synthesis or apoptosis. At the current
equal-volume division, the engine samples each molecule into one
sister with probability 0.5. Configure measured or synthetic values in the
model input. The count law does not add synthesis or turnover noise.

The local chemistry workspace holds 192 scalar values. Each species uses
three values. Each reaction, including a generated one, uses one value or two when counting is enabled.
If any profile exceeds this budget, the engine reuses bounded storage
across batches. The allocation and product stages share one temporary
array since they run in sequence.

Reactions within a substep request from the same pool amounts and commit
together. Each request is limited by the most depleted reactant in that
reaction. Reaction products are available to the next chemistry substep.
Replication uses the committed products in the same substep.

Set `replication.phase` and `exit_phase` to zero-based model phase indices.
The replication phase must have a single exit. Specify `nucleotide`,
`target_fmol` and `rate_fmol_per_min`. An optional `analog` and
`analog_weight` compete with the natural nucleotide. Both debit the
corresponding free pools and add to separate bound amounts. Only the
natural nucleotide advances progress. Synthesis ends when progress reaches the target
within a substep. Use `stress_per_fmol` for analog
incorporation, `shortage_stress_per_fmol` for unmet synthesis, and
`repair_per_min` for recovery. Set `arrest_threshold` and
`recovery_threshold` to enable hysteresis. `death_rate_per_stress` adds
an integrated hazard to the apoptosis choice. Optional `initial_progress`
is a fraction of the target and requires seeding in the replication phase.
`initial_stress` seeds checkpoint stress.

Set `cycle.initial_phase` and `cycle.initial_elapsed` to seed at the cell
type level. Coordinate CSVs can override them per cell with `phase_index`
and `phase_elapsed`. Mid-cycle seeds now start with the solid volume targets
of a cell that entered that phase normally. For example, starting in S
doubles the targets without changing the supplied cell size. This changes
growth and exchange in older runs that seeded cells after this transition.
Existing checkpoints retain their stored targets. Division partitions soluble and DNA-bound amounts
and begins a fresh replication round. The engine rejects ingestion or
fusion with chemistry enabled. Replication, lesion counts and molecular
checkpoints also require stable cell types. Transformations and asymmetric
type changes need explicit mappings for those states.

### Measured cell state

Use the same extra CSV columns for initial and scheduled cells. After
`x,y,z,type`, supply `volume` (positive µm³), `phase_index`, `phase_elapsed`, `pool_fmol.NAME`,
`replication_fraction`, `dna_nucleotide_fmol`, `dna_analog_fmol` and
`dna_lesions` where applicable. Blank entries retain the type defaults. A measured volume scales the cell compartments and solid targets together. Explicit molecular amounts remain in fmol.
`NAME` identifies the chemical species, including a membrane alias.
A positive replication fraction requires a replicating cell and enough
measured DNA-bound inventory to account for the copied template. Elapsed
minutes alone never set synthesis progress. A cell seeded partway through
fork-dependent S needs `initial_fired_origins`. Repeated, incompatible
or negative chemical measurements are errors.

### Cell-level protein synthesis

Add `protein_synthesis` beside `intracellular_chemistry` in a cell's
phenotype. The following fragment uses synthetic amounts and rates.
It runs on a finite ATP store. All pools belong to chemistry, including
the optional immature form.

```yaml
intracellular_chemistry:
  record_fluxes: true
  species:
    - {name: residues, initial_fmol: 4}
    - {name: ATP, initial_fmol: 6, inventory: {adenosine: 1}}
    - {name: ADP, inventory: {adenosine: 1}}
    - {name: nascent_P, inventory: {P: 1}}
    - {name: P, inventory: {P: 1}}
protein_synthesis:
  size_basis: total
  reference_volume_um3: 1000
  capacity_fmol_residues_per_min: 4
  amino_acid_pool: residues
  energy_pool: ATP
  spent_energy_pool: ADP
  proteins:
    - name: P
      synthesis_fmol_per_min: 2
      residues_per_protein: 2
      energy_per_protein: 4
      immature_pool: nascent_P
      maturation_per_min: 0.5
      half_life_min: 60
      recycling_fraction: 0.75
```

In Python use `ProteinSynthesis` and a sequence of `ProteinProduction`
records on the cell phenotype. Omission inherits the parent program.
A supplied block replaces it. Use `protein_synthesis: {proteins: []}`
to clear it. In a study, override a named protein using the same list
overlay rules as named chemical reactions.

- Scale capacity and requested rates by total or solid volume divided
  by the matching reference volume in µm³. `capacity_regulators` multiply
  the common ceiling. Each target supports its own `regulators`, optional
  zero-based live `phase` and nonnegative integer `priority`. Lower values
  claim capacity first. Priority defaults to zero. Ties share proportionally.
- Each fmol produced consumes the specified number of fmol of residues
  and ATP equivalents, returning the same amount of ADP as ATP spent.
  Use `fmol_ATP/fmol_protein` for study parameters bound to
  `energy_per_protein`. Replace the former ambiguous `fmol_ATP/protein`
  label in both the parameter and its reference after checking the value
  is a molar ratio. Direct numerical coefficients retain their meaning.
  Amino acids may alias a transport-only membrane pool. A reaction blocked
  on one material releases the remaining budget for feasible consumers.
  This progressive allocation applies when translation or ATP coupling
  is enabled. Each active request advances by an equal fraction until a
  required pool runs out. Other profiles keep the original allocation rule.
- Without a maturation pair, synthesis credits the mature pool directly.
  With one, a fraction `1 − exp(−k × dt)` of the opening immature pool
  matures per step. A zero rate retains new protein in that pool.
  Maturation costs no further ATP in this model.
- A positive `half_life_min` turns over free mature protein with rate
  `ln(2) / half_life_min` per minute. Optional `turnover_regulators`
  multiply that rate. Use `degradation_reactions` to name first-order
  reactions that remove one copy of a bound protein and preserve all
  partner tags. Include the protein name as an inventory tag on its forms.
  Declare `recycling_fraction` in [0, 1] for either loss route. The
  engine automatically returns this fraction of the residues. The
  remainder leaves the modeled inventory. For well accounting, map
  the amino acid field to `residues` in `inventories`.
- With `size_basis: solid`, optionally supply `solid_growth` or
  `SolidGrowth` with selected `proteins`, positive
  `solid_um3_per_fmol_residue` and `nuclear_fraction` in [0, 1].
  Their net incorporated residues replace live solid target relaxation.
  Accumulated changes are consumed once per phenotype update. Fluid
  dynamics continue independently. Do not also specify a biomass
  volume yield. No cell-cycle transition is implied by growth.

#### Coupled metabolic energy

To spend [realized metabolic supply](#atp-production-rate-accounting),
set `metabolism.atp.coupling` or pass `ATPCoupling` to `ATPAccounting`.
Supply the two energy pool names, reference volume and size basis as above,
`maintenance_fmol_per_min` and a positive
`max_recharges_per_carrier_per_min`. Remove independent ATP regeneration.
The reaction network must return ADP for ATP spent. A balanced precursor
reaction may add new ADP for use on the next substep.

Recharge is limited by realized supply, the carrier turnover ceiling and
the ADP available including that released by actual spending. Maintenance
has first claim. No carriers means no recharge. With no coupling the
metabolic readout has no effect on the chemical stores.

To model delayed recovery, set positive `maintenance_memory_min` and
include an inhibitory `capacity_regulators` entry with
`source: maintenance_shortfall`, `units: none`, `half` and `hill`.
The signal is an exponentially weighted fraction of unpaid maintenance.
It is zero at initialization and its input is zero when demand is zero.
It affects the following substep. No death event is attached to a deficit.

With `record_fluxes`, read `chemical_rate_<type>.<name>` in fmol/min
and `chemical_extent_<type>.<name>` in fmol. Generated names include
`synthesize_P`, `mature_P`, `degrade_P`, `atp_recharged`, `atp_unused`,
`maintenance_paid`, `maintenance_unmet` and `translation_capacity`.
Capacity uses residue units. The optional `pending_protein_solid` in µm³
partitions on division and daughters inherit `maintenance_shortfall_history`.
Both follow relocation and checkpoint restore. Models with these programs
reject type conversion or asymmetric division into a different profile.
See the [paired well example](well-study.md) for full inputs and outputs.

### Contact-sensitive chemistry

The optional regulator `membrane_contacts` in `cells` counts live neighbors
within the sum of cell radii at the last mechanics update. Adhesive reach
alone does not count. The first chemistry update precedes mechanics.
Seeding and division clear this count until the next mechanics update.
A snapshot exposes the most recent count. Image-derived area coverage
and relative pressure use different measurements.

### Replication forks

Use `replication.forks` or `ReplicationForks` in place of the legacy
capacity and rate. Supply `entry_phase` with one non-dividing transition
into `phase`. This mechanism owns both entry and completion. It cannot
share entry with the legacy molecular switch. See the [cell
profile under `cell`](../examples/flat_well/study.yaml) for the full schema.

- `template_bp` counts parental base pairs. `nucleotides_per_bp` is 2 for
  the full nucleotide budget or the GC fraction for dCTP alone. Divide the
  product by 602214076 molecules/fmol. Each progressing fork copies at
  `speed_bp_per_min`. Both normal and analog incorporations debit the
  respective free pools and advance copied template. This is a coarse-grained
  competitive incorporation model. Sequence-specific termination is unresolved.
- `licensed_origins` is the initial number of available sites. The early
  kinase route requires `licensing_kinase`, `early_kinase`, an
  `initial_phosphorylated` fraction, `phosphorylation_per_mM_min`,
  `dephosphorylation_per_min` and `early_firing_per_mM_min`. The
  alternative requires `late_kinase` and `late_firing_per_mM_min`.
  Kinase names refer to active intracellular species in whole-cell mM.
  The two per-origin propensities add, with the early term weighted by
  phosphorylated occupancy. A unit exponential waiting exposure selects
  first firing. The next phenotype update admits the cell to S. Further
  origin counts evolve as expectations. A fired origin contributes two forks.
- For separate base pools, set `additional_nucleotides_per_bp` to a map
  from internal species names to amounts in nucleotides per template base pair.
  For example, with `nucleotide: dCTP` and `nucleotides_per_bp: 0.41`, the
  other amounts can be `{dGTP: 0.41, dATP: 0.59, dTTP: 0.59}` for an
  illustrative double-stranded sequence. The sum cannot exceed 2. The pools
  are debited together and the shortest supply limits copying and gap repair.
  An analog replaces only the primary base. `dna_nucleotide` and
  `dna_analog` retain their primary-site units. The well ledger derives
  the other bound amounts from their sum and the declared composition.
  Omitting the map uses a single primary pool.
- With `origin_licensing` (`OriginLicensing` in Python), `licensed_origins`
  becomes a ceiling. Name two distinct internal pools, `free_helicase` and
  `loaded_helicase`, with identical inventories. A conserving reaction in
  `entry_phase` loads the latter. Available sites equal loaded fmol times
  602214076 divided by the positive integer `helicases_per_origin`, capped
  at the ceiling. The first firing requires at least one site and
  `minimum_loaded_origins` prepared sites. Zero removes the additional
  checkpoint. Seeds in S must have enough loaded material for
  `initial_fired_origins`. Division returns loaded material to the free
  pool before partition. Omit the block for fixed licensing.
- Optional `firing_regulators` multiply the combined initiation rate for
  both kinase routes. The [example](https://github.com/matthewpeterkort/PhysiCell/blob/6ca0c00283f21e5cfae37bb5a86da31f2736dca3/examples/flat_well/profiles/components/replication-control.yaml)
  uses active CHK1. This does not change the speed of a moving fork.
  An optional `max_concurrent_forks` limits active plus stalled forks.
  Supply an integer at least two and large enough for the initial cohort.
  Each substep admits new starts up to free capacity. The maximum
  turnover is copied template divided by the mean tract length (template
  bp divided by twice the prepared site count). Recycle at most the number
  of moving fronts needed to accommodate anticipated starts beyond spare
  capacity at the current firing rate. A kinase shutdown stops new starts.
  Existing moving fronts can keep copying until the template is complete.
  This is a population average without genomic coordinates. Omit the
  limit to keep the original unlimited model.
- `stall_per_min` and `restart_per_min` act on active and stalled cohorts.
  `stall_per_analog` is an optional probability per incorporated molecule.
  Poisson thinning gives a stop probability of
  `1 - exp(-stall_per_min × dt - probability × analog_molecules / active)`.
  Restart and `collapse_per_min` compete for the previously stalled cohort.
  Optional `restart_regulators` and `collapse_regulators` scale their
  respective rates independently using the same Hill responses as
  `firing_regulators`. A missing list leaves that rate constant.
  Each regulator sees the pools and signals at the start of the chemistry
  substep. The total rate sets the fraction of stalled forks that leave,
  and the relative rates allocate that fraction between restart and collapse.
  If both rates are zero, the cohort stays stalled.
  Optional collapse requires `bp_per_collapse`, `gap_fill_bp_per_min` and
  `daughter_fraction`. Each unresolved tract consumes remaining template
  without crediting synthesis. An unbiased draw chooses which sister
  receives the stated fraction. The inherited template consumes normal
  nucleotide before new initiation. Zero gap filling leaves those daughters
  blocked. Remaining forks close when the available template is exhausted.
- `dna_damage.lesions_per_collapse` requires an explicit `lesion_class`
  and collapse. The expected count remains distinct from fluorescent
  markers, stalled forks and unreplicated base pairs. Regulation can use
  `stalled_forks` in `forks` or `inherited_loci` in `loci` (remaining
  inherited bp divided by the configured tract size).

Snapshots report MCM occupancy, fired origins, active, stalled, restarted,
collapsed and completed forks, remaining and unresolved template, inherited
and gap-filled bp, inherited locus equivalents and physical firing and
synthesis times. A negative event time means the event has not been observed
in this lifetime. The population model treats forks as cohorts without
genome coordinates or explicit collisions.

#### Recovery from shortage and incorporated analog

Add `replication.forks.recovery` or set `ReplicationForks(recovery=ForkRecovery(...))`
to classify a stall by its cause. The
[gemcitabine example](../examples/flat_well/profiles/pilot/experiment.yaml#fork-recovery)
uses a study overlay with synthetic values. Load it with
`WellStudy.with_profile(path)` or pass `--add-profile path` to either Gross
runner. Both pool names and rates can be changed in the file.

| Field | Meaning |
| --- | --- |
| `shortage_restart_per_min` | Required base rate for restarting intact, substrate-limited forks. It is multiplied by the fraction of the opening substep demand the natural nucleotide pools can cover. Zero disables restart for this cohort. |
| `shortage_collapse_per_min` | Optional base rate for collapse during continued shortage. It is multiplied by one minus the same supply fraction. |
| `analog_repair_per_min` | Optional rate for excising a blocking analog and replacing its site with a normal base. Free analog washout alone leaves this cohort blocked. A repair requires opening nucleotide supply and a normal nucleotide still available after copying during the substep. |
| `excised_analog` | Required for positive analog repair. Name a distinct internal species with the same inventory tags and amounts per molecule as the analog. Excision transfers the drug moiety from DNA to this pool. Other reactions can process it from the next chemistry substep onward. |
| `repair_regulators` | Optional Hill factors on analog repair. These can read named molecular pools such as the concentration of a repair enzyme. Concentrations and rates come from the model. |
| `analog_collapse_per_min` | Optional competing exit for blocked forks. The analog remains in DNA on collapse. |

A configured collapse rate requires the same tract length, gap-fill rate and
daughter partition as ordinary fork collapse. Basal stalls still use
`restart_per_min` and `collapse_per_min`. With the recovery block omitted,
the one-cohort calculation and its checkpoint layout remain available.

Snapshots add `nucleotide_starved_forks` and `analog_blocked_forks`.
Both are expected counts already included in `stalled_forks`. They keep
replication factors occupied. Repair preserves the copied template length
and spends one normal base per replaced analog. The model approximates
masked chain termination as a stall at the incorporation substep and does
not resolve the neighboring base or map forks to genomic coordinates.
When the aggregate template is complete, other forks may have provided
coverage and remaining analog can stay bound in DNA. The checkpoint retains
both cohorts through a restart. Daughters start with fresh fork counts and
inherit only the configured unresolved tract burden and DNA material.

### Competitive nucleotide incorporation and polymerase exchange

Use the [`records.replicase-competition` fixture](../tests/fixtures/wells/experiment.yaml)
with a named analog to limit synthesis by a catalytic pool. In Python the
same block is `ReplicationForks(polymerase=ForkPolymerase(...), ...)`.
The pool named by `enzyme` is the amount of accessible active replicase in
fmol. It must be an internal species distinct from the substrates and the
enzymes in the fork response. One effective enzyme represents the selected
template sites on both strands. The [AU565 polymerase profile](../examples/flat_well/profiles/pilot/experiment.yaml#au565-polymerase)
adds synthesis, finite protein costs, inherited expression variation and
exchange after bypass. Its absolute kinetic inputs are synthetic.

Set `nucleotide_km_mM` and `analog_km_mM` to positive Michaelis constants.
Use positive `nucleotide_kcat_per_min` and nonnegative `analog_kcat_per_min`.
Omit `analog_weight` or keep its neutral value of one. Without the
polymerase block the original weighted competition and fork speed still apply.

For live concentrations in mM let `x = [nucleotide] / Km_n` and
`y = [analog] / Km_a`. Each accessible site can incorporate
`(kcat_n x + kcat_a y) / (1 + x + y)` primary bases per minute. The
fraction contributed by the analog is `kcat_a y / (kcat_n x + kcat_a y)`
when there is productive flux. Zero analog turnover permits binding without
incorporation. The existing fork speed caps motion in bp/min. Each moving
front can use at most one enzyme, and the count of working sites cannot
exceed the molecules available. Replicase is a catalyst. Base withdrawals,
including the additional nucleotides, still limit the actual copying.
Inspect the free pools, `dna_analog`, `replication_progress` and
`analog_blocked_forks` together.

Add the [`records.polymerase-handoff` fixture](../tests/fixtures/wells/experiment.yaml)
after the competition and tolerance profiles. Set
`ForkTolerance(handoff_per_mM_min=..., ...)` in Python. Each paid bypass
tract increments `fork_bypasses` and moves one front from `fork_engaged`
to `fork_handoff_waiting`. It holds its bypass enzyme and remains stalled.
Available replicase molecules in excess of moving fronts drive exchange at
the specified rate times their concentration. Only fronts waiting at the
start of this substep can return, at most one per spare enzyme. Exchange
returns the bypass enzyme, increments `fork_handoff_returned` and allows
ordinary copying on the next substep. Zero blocks exchange. Omitting the
rate returns the front immediately. The two handoff columns only exist in
runs configured to track them.

Finishing the aggregate template releases any remaining bound enzymes
without counting additional restarts. Pulse marks follow the fronts through
exchange. Checkpoints retain pending returns and marks. Division resets
these counts and partitions the enzyme inventories. The handoff adds four
scalars per slot, 16 bytes in single precision and 32 in double precision.
The law approximates polymerase exchange at a primer terminus and does not
resolve PCNA binding states or individual primer sequences.

### Dormant origins during S phase

Add `replication.forks.dormant_origins` in YAML or pass a
`DormantOrigins` instance to `ReplicationForks`. The
[example](../examples/flat_well/profiles/pilot/experiment.yaml#dormant-origins)
models extra initiation near stalled forks using population averages.
[Ge and colleagues](https://pubmed.ncbi.nlm.nih.gov/18079179/) found that
reducing the excess licensed MCM supply suppressed dormant origin use
under replication stress. The example's accessibility and rates are synthetic.

- `kinase` names an internal pool. `firing_per_mM_min` is a positive
  coefficient multiplied by its concentration and optional `regulators`.
  The local route has its own regulators. Include each shared requirement
  explicitly. The example retains the Treslin dependency and assumes local
  starts can proceed despite checkpoint suppression of ordinary starts.
- `sites_per_stalled_fork` is a positive mean number of nearby candidate
  licenses per opening stall. Ordinary starts have first use of the available
  licenses. The local candidate count is capped by the licenses left.
  Each substep a fraction `1 - exp(-rate × dt)` can fire, limited to two
  available fork slots per start. Both routes draw on the same nucleotide
  pools. No genomic positions are tracked.
- The route only operates in S. It cannot initiate entry from G1. Each start
  adds two fronts, leaves the original stall in place and increments
  `fired_dormant_origins`, a subset of `fired_origins`. The counter survives
  checkpoint restore and resets at division. `restarted_forks` records
  recovery of previous fronts separately. Omit the block to disable local
  firing and its extra counter.

### Intrinsic apoptosis

`intrinsic_apoptosis` or `IntrinsicApoptosis` names nine distinct internal
pools in fmol. Release between `mitochondrial_c` and `cytosolic_c` uses
`pore` abundance in molecules and `conductance_um3_per_pore_min`.
The two `*_fraction` volumes are fractions of total cell volume. The
concentration difference relaxes with rate `conductance × pores × (1/Vm + 1/Vc)`.
With `pore_counting: continuous` (the default), the mean pore count
conducts. With `whole`, only its integer part conducts. Both modes keep
the full amount in the chemical inventory. The [BAX example](https://github.com/matthewpeterkort/PhysiCell/blob/6ca0c00283f21e5cfae37bb5a86da31f2736dca3/examples/flat_well/profiles/components/bax-traffic.yaml)
adds reversible recruitment, pairing and assembly.

For rare openings choose `pore_counting: stochastic` in YAML or
`IntrinsicApoptosis(pore_counting="stochastic", ...)` in Python. The
[stochastic profile](https://github.com/matthewpeterkort/PhysiCell/blob/6ca0c00283f21e5cfae37bb5a86da31f2736dca3/examples/flat_well/profiles/components/stochastic-pores.yaml)
changes only that setting. Supply a single mass-action reaction forming one
pore from two binding partners, and a first-order reaction returning those
partners. Use the existing rates and regulators. Either rate may be zero.
The pore pool must start with a whole number of complexes, at most one
million, and uses automatic binomial partition at division. A separate
partition rule for this pool is invalid.

Each chemistry substep samples a Poisson association count from the
opening reaction rate. For identical partners the propensity uses
`N (N − 1)` in place of `N²` to exclude self-pairing. The partners are
continuous pools. The shared budget grants only events for which both
partners are available. Each original complex can dissociate with
probability `1 − exp(−k Δt)`. Newly formed complexes can conduct after
the chemistry update and become eligible for dissociation on the next one.
The realized reaction extents, free precursors and pore counts remain
visible in snapshots. The discrete model approximates a conducting unit.
It does not resolve individual mitochondria or a distribution of pore sizes.
Check the substep size when assembly or dissociation is fast.

Each cytosolic molecule bound to `apaf` creates one `loaded_apaf` monomer
equivalent. The available assembly amount is that pool divided by
`apaf_subunits`, a rapid assembly approximation. `pro9` converts to
`active9`, then `pro3` to `active3`. Each transfer is bounded by actual
precursor. The loader checks the conserved inventory for all four transfers.
Assembly, activation and cleavage coefficients use 1/(mM min) in cytosol.

#### Finite caspase-9 activity

The optional [caspase turnover profile](../examples/flat_well/study.yaml#caspase-turnover)
adds `caspase9_timer` to `intrinsic_apoptosis`. The Python equivalent is
`Caspase9Timer(released9="released9", release_per_min=0.05)`. The example
rate is synthetic. The [apoptosome timer experiments](https://pubmed.ncbi.nlm.nih.gov/19494828/)
motivate limiting catalytic activity to the bound form.

With this block, one `active9` represents one occupied scaffold. Its inventory
must include one `pro9` plus `apaf_subunits` copies of `loaded_apaf`.
`released9` names a separate inactive pool with the same inventory as
`pro9`. Change the inventory and any initial amounts together when enabling
the timer. Omission retains the previous free-enzyme convention.

During a substep, recruitment uses the opening free scaffolds and is capped
by their number. Each opening bound complex releases processed caspase-9
at a positive first-order rate `release_per_min` and returns the scaffold.
The integrated occupancy over that substep drives caspase-3 activation.
Newly recruited complexes act on the next step. The pools partition as
ordinary intracellular amounts, including occupied complexes. The example
also adds a separate reaction to inactivate XIAP-bound caspase-3, return
XIAP and retain the caspase inventory in `inactive3`. Remove that reaction
to isolate caspase-9 release. Neither reaction undoes cleavage or rescinds
a committed death.

#### Execution

Declare a `cleavage_target` and `mode`. In `observe`, integrated exposure
H to free active caspase reports expected cleavage `1 - exp(-H)`. There is
no death request. The optional `last_site_cleavage` mode requires a
positive integer `target_sites` N and an independently justified essential
structure. Under independent irreversible cleavage, the probability all
sites have been cleaved is `(1 - exp(-H))^N`. A single draw selects that
event time. Phenotype consumes it once, before division and competing
death choices. This mode excludes `death_rate_per_stress`. At division
each daughter starts with a renewed target. Protein amounts still split.
The example supplies no biological evidence for lethal last-site cleavage.

With lineage enabled, `origin_firing`, `synthesis_onset` and
`apoptosis_commitment` in `cell_fate.csv` use chemistry time. A subsequent
`death_onset` uses the phenotype clock. Scheduled `insertion` events in
`lineage.csv` occur after the image at that boundary. Disabled mechanisms
add no resident columns or checkpoint bytes. Fork, contact and apoptosis state use the
versioned molecular lifetime block. Restore rejects incompatible
experimental layouts. Lifetime draws are independent of the chemistry clock. Snapshots expose
`medium_changes_applied` after the first applied change.

### Binding and regulation

For a reaction with `law: mass_action` and `reactants: {A: 1, B: 1}`,
the requested extent in fmol is `rate × amount_A × [B] × dt`. Intracellular
concentrations in mM equal `1000 × amount_fmol / volume_um3`. Use a separate
first-order reaction to dissociate the complex. Give the complex the
inventory of both partners so setup can reject unbalanced stoichiometry.
For `reactants: {A: 2}`, the extent is `rate × amount_A × [A] × dt`.
Each reaction consumes two copies of A. Include any symmetry factor in
the supplied coefficient. A coefficient of three is unsupported.

Every regulator specifies a positive `half`, its `units`, a positive
`hill` exponent and an `effect`. For signal x, half-response K and exponent n,
`activate` multiplies the rate by xⁿ/(Kⁿ+xⁿ). The `inhibit` multiplier
is Kⁿ/(Kⁿ+xⁿ). Separate reactions can supply parallel routes or a basal rate.

| `source` | `name` | `units` | Quantity read at the start of a chemistry substep |
| --- | --- | --- | --- |
| `species` | Local species or membrane alias | `mM` | Concentration in the cell's current volume |
| `substrate` | Field name | Exact field units | Local extracellular concentration after transport |
| `pressure` | Omit | `none` | Most recent relative mechanical pressure |
| `dna_damage` | Omit | `lesions` | Expected unresolved lesions per cell, requires `dna_damage` |
| `replication_stress` | Omit | `none` | Existing model-defined stress, requires `replication` |

Reading a signal consumes no material. For a finite supply of ligand or drug,
configure membrane exchange and list the imported species as a reactant.
Use `cycle_state` to vary chemistry during rest. It reads the last committed
phenotype state. Active cells remain in their live phase until a transition.

### DNA damage

`dna_damage.initial_lesions` sets a nonnegative expected count. Fractions
are allowed. `lesions_per_min` supplies an induction rate and `repair_per_min`
sets a first-order removal rate. Their optional `induction_regulators` and
`repair_regulators` use the same response inputs as reactions. The production
rate and each yield default to zero when omitted.

Additional lesion sources use the realized replication increment for this
substep. `synthesis_lesions_per_fmol` multiplies incorporated normal nucleotide,
`analog_lesions_per_fmol` multiplies incorporated analog and
`shortage_lesions_per_fmol` multiplies unmet demand. These yields require
replication. The analog yield requires an analog pool. If A is the sum of
all new lesions over the substep and x is the regulated repair rate times
the substep duration, the expected count becomes
`L × exp(-x) + A × (1 - exp(-x)) / x`. At zero repair it becomes `L + A`.
This assumes uniform production during the substep. Reactions sense the new
count on the next substep.

At division the new ID receives `daughter_fraction` of the residual count
(default 0.5, range 0 to 1). The continuing ID retains the remainder.
Both daughters inherit the same intensive replication stress. Repairing a
lesion changes the lesion count only. DNA-bound material stays in its ledger.

### Molecular checkpoint

Use `molecular_checkpoint` to control one live transition with a named
internal activity species. `phase` must have one non-dividing, non-removing
exit to `next_phase`. When modeling replication, that destination must be
`replication.phase`. Other phases retain their usual rules.

At seeding and on entry to the checkpoint phase, the cell rests if activity
is at or below `pause_mM`. The phenotype step samples the updated pools and
volume. Rest persists until activity reaches `resume_mM`. The cell can
pause again before commitment. Set
`0 <= pause_mM < resume_mM <= commit_mM`. Between recovery and commitment
the cell is cycling in the same phase. The elapsed phase time includes time
spent resting. Death takes precedence in either mode.

| Mode | Decision when activity reaches `commit_mM` |
| --- | --- |
| `molecular` | Enter the next phase immediately on this phenotype update. A growth control or rule targeting that same clock would conflict and is rejected. |
| `gated_clock` | Allow the existing fixed or stochastic clock to act. Activity must still be high enough when the clock fires. |

Entry into the destination phase commits the transition. A later fall in
activity cannot reverse it. DNA synthesis starts on the next chemistry
update and the existing completion and stress checks still control S exit.
Snapshots add `dna_lesions` and `quiescent` (0 or 1) only for networks
using the corresponding mechanisms. In mixed populations a type without
that mechanism has zero in the column. Both columns survive relocation and
restart. Existing inputs need no migration. Replication now credits the
amount removed from each floating-point pool. This can move completion
by a time step in runs near a numerical threshold.

See the [reusable checkpoint example in `records.checkpoint`](../tests/fixtures/wells/experiment.yaml)
for a complete model.

### Chemistry output

Compact snapshots record removed pools and reaction extents in the
`removed_chemistry_fmol` metadata. The removal ledger includes the
unreleased fraction of a membrane pool discarded during lysis. For
absolute well balances, account for additions and replacements in the
medium protocol and any other processes that exchange with the domain.
With `track_lineage` enabled, `cell_fate.csv` reports committed live
phase changes and death onset for every cell type, including cells
without replication chemistry. The file appears on the first such event.
The phase index is the destination in the live cycle. Division and
removal remain in `lineage.csv`. Models that track lineage without
replication now reserve room for five events per slot instead of three.
With tracking disabled no event buffer is allocated.

The [mechanistic well fixture in `records.mechanistic`](../tests/fixtures/wells/experiment.yaml)
uses synthetic coefficients and exercises dosing and washout.

## Initial cells

| YAML path | Support and effect |
| --- | --- |
| `user_parameters.number_of_cells.{type,value}` | Required. Use `type: int` and the number of randomly generated cells **per cell type**. Use zero for CSV-only initialization. |
| `initial_conditions.cell_positions` | Enable the source and supply named `cells` with optional `defaults.cell_type`, or supply a CSV filename with an optional folder. Python accepts `InitialConditions(positions=CellPlate(cells=...))`. See [the study plate example](well-study.md#specify-the-cells-at-plating) and the [external CSV format](../examples/tumor_immune/cells.csv). |
| `cell_definitions[].initial_parameter_distributions.enabled` and `distributions[].{enabled,behavior,type,check_base}` | Limited to supported initial overrides. Both `enabled` fields and `check_base` default to true when absent. `check_base` enables checking the configured base behavior against the sampling range. |
| `distributions[].{min,max,mu,sigma,lower_bound,upper_bound}` | Use `min` and `max` for `Uniform` or `LogUniform`. Use `mu` and `sigma` for `Normal`, `LogNormal` or `Log10Normal`, with optional truncation bounds. Normal distributions require positive `sigma` and an open sampling interval. |

The engine accepts per-cell volume, custom scalars, secretion and uptake rates, secretion targets, net export, adhesion affinities, attachment limits, apoptosis and necrosis rates, migration speed, movability, damage and repair rates, and the interaction settings below. Per-cell migration bias and cycle entry still produce a validation error.

Named cells require `position_um` as three coordinates and a `cell_type`
unless supplied by the plate. Optional overrides include `volume_um3`,
`phase_index`, `phase_elapsed_min`, `pools_fmol` by species, and
`lesions_by_class` by lesion class. Use `behaviors` for named behavior and
custom scalar overrides, including uptake, secretion, adhesion, and attack
settings. The native loader checks the names against the loaded model.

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

`cell_rules[].{enabled,protocol,version,format,folder,filename,csv_data}` loads a CSV ruleset. Enable it and provide inline CSV text in `csv_data` or set `filename` with an optional `folder`. The defaults for enabled sets are `CBHG`, `3.0` and `csv`. Each row gives cell type, signal, direction, behavior, response endpoint, half-max, Hill power and the numeric apply-to-dead flag. For example: `tumor,pressure,decreases,cycle entry,0,0.25,3,0`.

| Kind | Supported names |
| --- | --- |
| Inputs | Extracellular substrate concentrations, internalized amounts, metabolic uptake/release/consumption, intracellular concentrations, oxidative/glycolytic/total ATP production rates, extracellular pH, biomass production, hypoxia memory, gradient magnitude, volume, time, custom scalars, pressure, damage, damage delivered, attacking, total attack time, death state, and live, dead, apoptotic, necrotic, and cell-type contacts. Basement membrane and other-dead contacts read zero in stock models. |
| Targets | Substrate exchange, custom scalars, cycle entry and phase exit rates, apoptosis and necrosis, motility and chemotaxis, movability, damage and repair, adhesion and repulsion, attachment and detachment, phagocytosis, fusion, attack settings, immunogenicity, type transformation, and asymmetric division probabilities. |

Behavior aliases share one rule per cell type and target. Their signals are processed in file order.

The signal `metabolic uptake of glucose` reads that cell's most recent realized glucose uptake in fmol/min. Substitute the configured nutrient name for `glucose`. The cell type must have a matching uptake curve. A cycle rule can use this signal even when competition has just emptied the voxel. Adding uptake alone leaves the cycle and death rates unchanged.

Pressure and contacts come from the most recent mechanics pass. A contact count for a named type includes live and dead neighbors of that type. Rules evaluate during phenotype updates. Cycle rates apply to the current live-cycle update, substrate rates to subsequent field exchange, attack rates to subsequent mechanics passes, and transformation rates to the next phenotype update. See the [extended tumor–immune example](../examples/tumor_immune_extended/README.md) for a model that uses these inputs.

## CUDA-specific settings

- `options.gpu_mechanics_bin_width` accepts 10, 15 or 30 µm. The spatial traversal default is 10 µm. Ordered contacts use 30 µm.
- `options.gpu_spring_degree` reserves a positive maximum number of links per slot. The engine rejects an explicit budget below the model requirement.
- [Scheduled insertion](user-guide.md#schedule-cell-insertion) uses `cell_insertions[]` with a `time` in minutes and either an external `positions` file or inline `cells` with optional `defaults.cell_type`.
- [Launch settings](user-guide.md#launch-settings) cover capacity, GPU count, checkpoints, snapshot format and diagnostics.

When adding support for an upstream setting, update its entry here and check the XML converter, host configuration reader and resident CUDA path. A converter accepting a setting is only the first of those checks.

## Variable protein production

The [paired example](https://github.com/matthewpeterkort/PhysiCell/blob/6ca0c00283f21e5cfae37bb5a86da31f2736dca3/examples/flat_well/profiles/components/production-variation.yaml) exercises two independent
controls. In Python use `TranslationActivity` on a `ProteinProduction`
and `ExpressionCapacity` groups on `ProteinSynthesis`. Native YAML uses
the same field names in the cell's `protein_synthesis` block.

```yaml
proteins:
  - name: P
    synthesis_fmol_per_min: 0.000006
    residues_per_protein: 200
    energy_per_protein: 800
    translation_activity:
      on_rate_per_min: 0.05
      off_rate_per_min: 0.05
      initial: stationary
      daughter: inherit
expression_capacities:
  - {name: regulator, targets: [P], log_sigma: 0.25, rho: 0.6}
```

These are synthetic values. The synthesis coefficient applies while active
at the reference volume. Both switching rates must be positive. Set
`initial` to `stationary`, `"on"` or `"off"`. At birth `daughter: inherit`
keeps the mother's current activity and draws a new wait. `stationary`
redraws the state. Every switch contributes to the integrated active time.

Each capacity group shares a dimensionless multiplier across its named
targets. A target can occur in one group. `log_sigma` is the standard
deviation on the log scale. `rho` is the generation-to-generation
correlation of the standardized log capacity. Neither parameter sets a
daughter's fate. Both mechanisms alter demand before shared translation,
amino acid and ATP allocation.

Snapshots include `translation_active_time_P_min`, `translation_requested_P_fmol`
and `expression_capacity_P` for configured targets. The first two counters
restart at birth. The activity clock only accumulates for switched targets.
Enable `record_fluxes` to see `chemical_extent_CELLTYPE.synthesize_P`.
This extent splits at division. Subtract the inherited extent to compute
the new production of a daughter.

### Low-copy proteins

Add `counting: {initial_molecules: 37}` to a free protein target or use
`CountedProtein(initial_molecules=37)`. This example value is synthetic.
Keep the matching internal species empty in the chemistry input.
Use one chemistry substep. Mature products draw Poisson requests.
Opening molecules turn over with probability `1 - exp(-k Δt)`. A newly
made molecule can first turn over in the following update. Daughter counts
use a complementary binomial split with equal volumes.

The allocator first computes the continuous budget shares. It commits
whole events and redistributes feasible remainder by priority and a
seeded target order. Committed extents charge the shared pools. The count
path excludes maturation, structural growth, manual splits and competing
continuous consumers of that protein. Each counted profile uses one
additional workspace scalar per reaction. The supported pool size and
Poisson mean per step are each at most one million molecules. An update
that exceeds the pool limit fails. Reduce the physical timestep to test
sensitivity to event grouping. Use the continuous model for abundant targets.

### Counted transcripts and promoter switching

[The runnable reporter in `records.gene_expression`](../tests/fixtures/wells/experiment.yaml) separates
a promoter, RNA, free cyclin, active cyclin–CDK2, and DNA incorporation. Its
short times and all numerical inputs are synthetic. [Raj and colleagues](https://doi.org/10.1371/journal.pbio.0040309)
counted transcripts from a mammalian reporter. Their burst observations
motivate the two-state mechanism. An individual gene in a particular line
needs its own measurements.

Under `intracellular_chemistry`, link a free internal RNA species to two
named reactions. The synthesis reaction has law `constant` in fmol per
active minute and produces one transcript. Use its regulators for the effect
of the environment or a transcription factor. A chromatin locus can modulate
the same reaction. A first-order decay consumes only one transcript with
the transcript as driver and a rate in 1/min. Both reactions need an
explicit rate, including an intentional zero. Other reactions and
translation can read this species as a regulator. They cannot also change
its amount. Here is the additional entry for the reporter.

```yaml
gene_expression:
  - transcript: cyclin_RNA
    synthesis: transcribe
    decay: decay
    initial_molecules: 0
    on_rate_per_min: 0.3
    off_rate_per_min: 0.15
    initial: "on"
    daughter: inherit
    daughter_fraction: 0.5
```

```python
from dataclasses import replace
from physicell import Model

model = Model.from_yaml("tests/fixtures/wells/experiment.yaml#gene_expression", input_root=".")
cell = model.get_cell_type("cancer")
network = cell.phenotype.intracellular_chemistry
gene, = network.gene_expression
# A silent promoter and 120 remaining messages. Decay and translation still operate.
silent = replace(gene, initial="off", initial_molecules=120, on_rate_per_min=0)
cell.configure(intracellular_chemistry=replace(network, gene_expression=[silent]))
model.validate()
```

`GeneExpression` takes the same arguments. Use `stationary` to sample a
starting or daughter state with probability ON equal to
`k_on / (k_on + k_off)`. Both zero is allowed only with an explicit start
and `inherit`. Sojourns are exponential, with an absorbing state at zero
exit rate. Each daughter starts an independent sequence of waits. Inherit
copies the state immediately before division. The new daughter's binomial
probability for each molecule is `daughter_fraction`, and the other cell
keeps exactly the remainder. Initial and inserted CSV rows can override
`pool_fmol.cyclin_RNA` in whole molecules divided by 602214076. A manual
division partition of that pool is invalid.

At each chemistry substep the simulation integrates the active duration,
makes a Poisson request and samples binomial loss from the opening count
with probability `1 - exp(-effective_decay_rate * dt)`. Translation sees
the opening concentration. Newly made RNA becomes available at the next
substep. Refine substeps to check this splitting error. Synthesis pays
the user-declared NTP, ATP and other costs per whole granted event from
the same budget as other reactions. An explicitly external reaction
represents a source or sink outside the inventory. The reporter instead
returns spent carriers and nucleotide residues. A counted pool or Poisson
mean over one million molecules fails, as does an interval exceeding a
million switches. The model omits individual alleles, elongation times
and ribosome positions. Omit the list to keep continuous reactions.

Observe `promoter_on_cyclin_RNA`, the active minutes since birth
(`transcription_active_time_cyclin_RNA_min`), the cumulative pre-sampling
mean (`transcription_requested_cyclin_RNA_fmol`) and
`transcript_molecules_cyclin_RNA`. The ordinary pool is still in fmol.
Use `record_fluxes` to distinguish the demand from fulfilled synthesis
and loss. Extents split equally at division, so use both sisters for
balances across a split. Promoter clocks and counters follow a moved
cell, stop at death and restart from saved state. Removal uses the
ordinary chemical cargo ledger. The existing restrictions on counted
pool transfers across cell types, phagocytosis and fusion apply.

### Spindle checkpoint, segregation and cleavage

Use the [`records.mitotic_fidelity`](../tests/fixtures/wells/experiment.yaml)
for a complete numerical example. In `intracellular_chemistry.mitosis`
(or Python `Mitosis`) choose the final dividing phase of an ordered
G1 → S → … → M → G1 cycle with a replication model. Keep the G1 and
replication gates. The spindle owns the final gate. Omit `mitosis` to
retain the original clock and partition. A merged G2/M phase gives only
an effective spindle interval.

| Input | Meaning |
| --- | --- |
| `phase`, `reference_units` | Division phase index and positive integer number of equal DNA groups in the unreplicated reference template. The latter defines the reference for the replication target. |
| `attachment_per_min`, `detachment_per_min` | Capture of each unattached group and release of each attached group, in 1/min. |
| `merotelic_probability`, `correction_per_min` | Probability that a new attachment connects to both poles and rate of its conversion to a correct attachment. Both kinds satisfy the attachment checkpoint. |
| `nondisjunction_probability` | Probability that an uncorrected merotelic group delivers both copies to the same pole at separation. |
| `daughter_gain_probability` | Conditional probability that the new ID receives both copies of that group. Use 0.5 for unbiased orientation. |
| `cytokinesis_failure_probability` | Probability of failing to separate into two cells, given an aligned, live exit. |
| `slippage` | Optional `MitoticSlippage(cyclin="cyclin_B", below_mM=0.001)` in this synthetic example. While the checkpoint remains unsatisfied, a fall below the chosen concentration permits exit without division. Configure production and turnover of the internal cyclin separately. |

Set probabilities in [0, 1]. Multiply the relevant rate or conditional
probability by existing Hill controls in `attachment_regulators`,
`merotely_regulators`, `correction_regulators` or `failure_regulators`.
The latter is sampled on the last chemistry update before the attempted
exit. The hazards describe effective motion. There is no implicit motor,
fuel cost or checkpoint protein threshold. To require finite energy,
charge ATP and return ADP when activating a motor and use its concentration
to control attachment, as in [the shared-carrier check](../tests/python/integration/test_mitosis_run.py).
The model resolves no individual microtubules or chromosome identities.

For unbound fraction U and merotelic fraction M, integrate
`dU/dt = k_off (1-U) − k_on U` and
`dM/dt = k_on p_wrong U − (k_off + k_correct) M` analytically at
each chemistry substep. Draw the three destinations for each starting
group class with conditional binomials. Chemistry reads opening spindle
counts, as it does the other molecular pools. The phenotype clock reads
the updated spindle and cyclin. Death competes before any live exit.
A held cell keeps its elapsed time. Restoring capture can release a
previously completed clock at the next phenotype update.

An ordinary exit creates two lifetimes. A missegregation redistributes
integer copies and partitions the tracked DNA-bound nucleotide and analog
in the same proportions. Total groups across a split equal twice the
unreplicated group count. Cells with zero groups cannot start another
round or transcribe from a configured promoter or chromatin locus.
They can still translate previously synthesized RNA. An ordinary external
source remains independent of DNA content. Protein, residual lesions and other stores follow their own declared
partition rules. Corrected attachment can prevent a missegregation without
changing M duration. The binary model cannot resolve three or more
daughter poles or distinguish losses and gains of specific chromosomes.

Cleavage failure retains two nuclei. Slippage here retains one nuclear
compartment. Both double the next template in the same cell and return
to G1 without a new lifetime. They retain protein, damage and checkpoint
history, unload helicase and carry forward missing tracts. The next S
target scales with template count. Fork speed, enzyme capacities and
the available origin budget remain independent inputs. To block re-entry,
couple a declared inhibitor to a G1 gate. An altered copy count alone
never forces death. This choice allows testing both re-entry and arrest.

Provide `chromosome_units` on a plating or insertion CSV to override
the reference count. The reference and imported counts must lie in
1…8,388,608. Larger rounds fail before integer group accounting loses
FP32 precision. For an M founder, optionally supply both
`unattached_units` and `merotelic_units` with sum at most the template
count. Otherwise M starts unattached. Use `dna_nucleotide_fmol` and
`dna_analog_fmol` to label any already bound material. The grouped
template changes demand and never creates free or labeled nucleotide.
Founder shuffling keeps these inputs linked to phase and replication.

```python
from dataclasses import replace
from physicell import Model

model = Model.from_yaml("tests/fixtures/wells/experiment.yaml#mitotic_fidelity", input_root=".")
cell = model.get_cell_type("cancer")
network = cell.phenotype.intracellular_chemistry
errors = replace(network.mitosis, merotelic_probability=1)
cell.configure(intracellular_chemistry=replace(network, mitosis=errors))
model.validate()
```

Read `chromosome_units` (the unreplicated template count),
`replication_target` (fmol), `unattached_units`, `merotelic_units`,
`missegregated_units` and `chromosome_imbalance` (absolute difference
from reference). The latter two and `unattached_units` can regulate
reactions in units of `groups`. The error count describes the last
separation and is shared by sisters. Count it once per maternal event.
`mitotic_outcome` codes are 0 before first exit, 1 for ordinary division,
2 for missegregation even if net counts balance, 3 for failed cleavage
and 4 for slippage. `cell_fate.csv` records exceptional outcomes with
stable IDs. The first synthesis remains the lifetime onset. Use
`read_events` or `Lifetime.cycle_events` for repeated rounds after an
exit without division. Keep `track_lineage` enabled for event output.
Restart with the same model. Old inputs have no extra checkpoint columns.
Existing replication restrictions on type change, ingestion and fusion
apply. Death freezes spindle progression. Removal exports the bound
amounts through the chemical loss ledger.
