# Moving model inputs to configuration v2

PhysiCell reads configuration v2 YAML or a verified `PCM2` FlatBuffer. Re-author older YAML against the current schema and regenerate binary inputs from that source. Check the [field inventory](configuration-fields.md) and [settings reference](settings-reference.md) for the active paths and units.

## Import upstream PhysiCell XML

From a checkout, translate the upstream XML and validate the resulting YAML with the built CLI.

```sh
python tools/models/convert_model_xml.py path/to/PhysiCell_settings.xml path/to/model.yaml
./project_gpu --validate path/to/model.yaml
```

Keep the referenced scientific data available. The importer converts supported upstream settings, resolves relative file references, and assigns canonical identifiers. It preserves external names needed by retained position and rule CSVs or snapshot consumers. For XML that depended on the default cell, the importer makes that parent explicit. Compiled model callbacks require a separate port. See the [model support table](user-guide.md#model-support).

## Re-author earlier YAML or Python

| Input | Configuration v2 |
| --- | --- |
| Domain with individual bounds and per-axis spacings | Use `domain.x`, `y` and a common `spacing`. Supply `z` for 3D or `thickness` for 2D. |
| Substrate and cell-definition lists | Use ordered `substrates` and `cells` mappings keyed by lowercase snake_case IDs. Move cell traits alongside `parent` and `profile`. |
| Implicit default-cell inheritance | Name the biological `parent` explicitly. Preserve previous effective values with explicit overrides or clearing maps where needed. |
| Numeric cycle codes and string time or rate values | Use the named `cycle.model` or `death[].model` and numeric rates, durations and indices. |
| Seed and population user parameters | Set `options.seed` or `options.clock_seed` and `initial.random_per_type`. Use typed `parameters` for experiment metadata. |
| External positions, scheduled batches and rule files | Use `initial.filename`, `insertions[].positions` and `rules[].filename`. Use `lattice` for exactly regular positions and `rows` for typed rules. |
| Python constructors with wire-oriented keywords | Use generated classes with snake_case keywords. Use dictionaries for named collections and flat scalar maps. Read or edit through the live `Model.settings` mapping. |

Preserve cell, substrate and custom-data declaration order. Cell IDs default to declaration indices. Keep meaningful zeros, false flags and empty maps. Preserve seed choices and placement order when replacing position inputs. For external CSV columns or snapshot names, use `native_names` to bind those external spellings explicitly. A `label` is presentation text.

## Binaries, checkpoints and snapshots

Repack models using `Model.to_bytes()`. Binary configuration from before PCM2 cannot be loaded by the current model readers. A checkpoint requires the same run input fingerprint, including external files, and compatible engine and run settings. To continue a run started with an older configuration generation, keep its original executable, inputs and checkpoint together. For a re-authored input, start a fresh run.

Snapshots are independent of input and checkpoint identity. Continue to read archived snapshots with the [snapshot API](user-guide.md#read-saved-cells-and-fields). The [frozen replay tests](../tests/fixtures/schema_migration/README.md) compare the native preparation and short-run outputs before and after the configuration cutover.
