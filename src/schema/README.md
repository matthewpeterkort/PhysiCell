# Configuration contracts

[Model](model.fbs) is the root for a concrete model. It includes [run controls](run.fbs), [cell definitions](cell.fbs), [plates and starting cells](plate.fbs) and [well settings](well.fbs). Cell phenotypes refer to [chemistry](chemistry.fbs), [replication](replication.fbs), [expression](expression.fbs) and [metabolism](metabolism.fbs). [Regulation](regulation.fbs) supplies shared regulators. [Common types](common.fbs) represent named entries and arbitrary metadata.

## Editing and generation

Edit the tables here. Run `make flatbuffers` using the [pinned compiler](../../third_party/flatbuffers/README.md). Commit the [host headers](../generated/cpp/physicell_api) and [Python bindings](../python/physicell/_generated) together. Run `python tools/codegen/generate_flatbuffers.py --check` to compare all outputs byte for byte. The `make check-schema` target requires this check and resolves the pinned compiler with the repository installer.

The generator reads one declaration per line and uses FlatBuffers to generate both language bindings. Keep YAML identifiers and units case sensitive. Append new fields to retain wire order. Use `= null` for scalars, including flags and counts. A missing value then differs from false or zero. Vectors of key/value tables represent ordered mappings. Keep configuration defaults and inheritance in C++ model preparation.

FlatBuffers attributes carry input constraints. Use `mandatory` for a field required in YAML and `allowed` for the accepted spellings of a string policy. The plate reader uses `coordinates`, `type_column` and `column` to identify coordinates, cell types and native override columns. The generator derives Python bindings for every table. It emits C++ visitors only for tables the YAML reader visits from the model root.

## Shared input tables

The owning field determines the meaning and units of each value. Public YAML and generated constructor inputs use lowercase snake_case. Construct Python records with the generated classes. Named collections map identifiers to typed values. The `map_key` and `map_value` attributes project an ordered vector onto a mapping.

| Shared type | Fields that use it |
| --- | --- |
| `ResponseCurve` | `crowding`, `biomass` |
| `SubstrateCoefficient` | `stoichiometry`, reaction `inputs` and `outputs` |
| `NamedValue` | Interaction and transformation rates, division probabilities and adhesion affinities |
| `InitialPopulation` | `initial` in models, studies and study records |

## Host boundary

The [YAML loader](../core/io/input/yaml_config.cpp) checks a selected record against the schema, reports errors with source locations and releases the document. The [binary loader](../core/io/input/model_config.cpp) verifies the buffer and unpacks it. Both loaders own a single generated `ModelT`. Simulation readers validate its fields and prepare host records. Generated types never enter kernels or checkpoints.

Mark strings and vectors with `preserve_empty` when omission and an explicit empty value have different meanings. The generator adds C++ presence flags and preserves them through copy, pack and unpack without changing the wire format. For example, omitting metabolism inherits the parent block, while `metabolism: {uptake: []}` clears it.

Cells select reusable trait blocks with `profile`. A local block replaces the corresponding profile block. A concrete cell may inherit biological settings by naming an earlier cell as its `parent`. Initial distributions are local to the cell and can also come from a profile.

Use `label` for display text. Both readers require canonical identifiers, which also appear in snapshot columns and input CSVs. Use `tools/models/convert_model_xml.py` to import upstream PhysiCell XML.

The [Python adapter](../python/physicell/messages.py) exposes editable YAML keys over the generated object graph. Import typed authoring records from [`physicell`](../python/physicell/__init__.py). Python checks the structure and C++ validates engine semantics. Resolve parameter placeholders before constructing a concrete model. Binary buffers preserve typed values but lose YAML comments and scalar spellings.

## Schema checks

Run `make check-schema` to compare the generated C++ reflection slots, YAML visitors and Python metadata, then exercise both native readers on synthetic inputs. The probe stops before model preparation. Study records use the Python adapter. The check also runs through `make check-boundaries` and `make lint`.

PC002 protects wire slots and presence attributes using the [pinned PCM2 inventory](wire-baseline-pcm2.txt) and the PCM2 schema at the Git merge base. Append optional fields and retain reserved wire slots. Set `PHYSICELL_SCHEMA_BASE` to compare against another ref. When that merge base predates PCM2, PC002 checks that the proposed PCM2 inventory exactly matches the schema. Binary model inputs require the `PCM2` identifier. Regenerate binaries written with the draft v2 schema from canonical YAML or Python sources.

The [configuration reference](../../docs/settings-reference.md) describes authoring and runtime behavior. Keep schema annotations such as `units`, `authoring_default`, `inheritance` and `empty_clears` consistent with native preparation.

PC701 requires each new schema to be included directly or indirectly from `model.fbs`. For each added Model field, supply a valid YAML model under `tests/fixtures/schema/` that uses it. The coverage check walks these files and the metabolism and glioblastoma examples. `make check-native-contracts` prepares the same inputs through both native paths. PC001 checks validation tests throughout `tests/python`. Mark them `@pytest.mark.native` and call `validate_input(model)` to exercise both paths. Add a behavioral test in [test_composition.py](../../tests/python/api/test_composition.py) for each new composition helper.
