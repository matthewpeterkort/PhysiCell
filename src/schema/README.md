# Configuration contracts

[Model](model.fbs) is the root for a concrete model. It includes [run controls](run.fbs), [cell definitions](cell.fbs), [plates and starting cells](plate.fbs) and [well settings](well.fbs). Cell phenotypes refer to [chemistry](chemistry.fbs), [replication](replication.fbs), [expression](expression.fbs) and [metabolism](metabolism.fbs). [Regulation](regulation.fbs) supplies shared regulators. [Common types](common.fbs) represent named entries and arbitrary metadata.

## Editing and generation

Edit the tables here. Run `make flatbuffers` using the [pinned compiler](../../third_party/flatbuffers/README.md). Commit the [host headers](../generated/cpp/physicell_api) and [Python bindings](../python/physicell_api) together. Run `python tools/codegen/generate_flatbuffers.py --check` to compare all outputs byte for byte. The lint target runs this check when `FLATC` is set or `flatc` is on the search path.

The generator reads one declaration per line and uses FlatBuffers to generate both language bindings. Keep YAML identifiers and units case sensitive. Append new fields to retain wire order. Use `= null` for scalars, including flags and counts. A missing value then differs from false or zero. Vectors of key/value tables represent ordered mappings. Keep configuration defaults and inheritance in C++ model preparation.

FlatBuffers attributes carry input constraints. Use `mandatory` for a field required in YAML and `allowed` for the accepted spellings of a string policy. The plate reader uses `coordinates`, `type_column` and `column` to identify coordinates, cell types and native override columns. The generator derives Python bindings for every table. It emits C++ visitors only for tables the YAML reader visits from the model root.

## Shared input tables

The parent field determines the meaning and units of each value. YAML keys and binary field order are unchanged. Code that constructs generated objects directly should use the following names.

| Previous types | Shared type | Fields that use it |
| --- | --- | --- |
| `PressureInhibition`, `MinimumBiomass` | `ResponseCurve` | `crowding`, `biomass` |
| `BiomassStoichiometry`, `CarbonTerm` | `SubstrateCoefficient` | `stoichiometry`, reaction `inputs` and `outputs` |
| `NamedRate`, `AdhesionAffinity` | `NamedValue` | Interaction and transformation rates, division probabilities and adhesion affinities |
| `StudyInitialConditions`, `InitialConditions` | `InitialConditions` | `initial_conditions` in models, studies and study records |

## Host boundary

The [YAML loader](../core/io/input/yaml_config.cpp) checks a selected record against the schema, reports errors with source locations and releases the document. The [binary loader](../core/io/input/model_config.cpp) verifies the buffer and unpacks it. Both loaders own a single generated `ModelT`. Simulation readers validate its fields and prepare host records. Generated types never enter kernels or checkpoints.

Mark strings and vectors with `preserve_empty` when omission and an explicit empty value have different meanings. The generator adds C++ presence flags and preserves them through copy, pack and unpack without changing the wire format. For example, omitting metabolism inherits the parent block, while `metabolism: {uptake: []}` clears it.

The retired free-form mechanics options and interior Dirichlet settings retain their original wire slots. The C++ loader converts these fields to typed settings before model preparation and rejects unknown keys. Python rejects these buffers during unpacking. Export YAML with the original package and reload it with `Model.from_yaml()`. Use matching Python and native packages to write and read new buffers.

The [Python adapter](../python/physicell/messages.py) exposes editable YAML keys over the generated object graph. Use [generated classes](../python/physicell_api) directly for specialist settings. Python checks the structure and C++ validates engine semantics. Resolve parameter placeholders before constructing a concrete model. Binary buffers preserve typed values but lose YAML comments and scalar spellings.

## Schema checks

Run `make check-schema` to compare the generated C++ reflection slots, YAML visitors and Python metadata, then exercise both native readers on synthetic inputs. The probe stops before model preparation. Study records use the Python adapter. The check also runs through `make check-boundaries` and `make lint`.

PC002 protects the slots and presence attributes in [the original inventory](wire-baseline.txt). Each line lists a table followed by its fields in wire order. Keep this inventory fixed when appending fields. New fields on existing tables must be optional so older inputs remain readable. CI also checks the schemas at the PR merge base. For bases older than the inventory, it accounts for the shared table names above, the two retired slots and added `preserve_empty` annotations. Fetch the target branch and its history before running the check. Set `PHYSICELL_SCHEMA_BASE` to compare against another Git ref locally. An unresolved ref or missing merge base fails the check.

PC701 requires each new schema to be included directly or indirectly from `model.fbs`. For each added Model field, supply a valid YAML model under `tests/fixtures/schema/` that uses it. The coverage check walks these files and the metabolism and glioblastoma examples. `make check-native-contracts` prepares the same inputs through both native paths. PC001 checks validation tests throughout `tests/python`. Mark them `@pytest.mark.native` and call `validate_input(model)` to exercise both paths. Add a behavioral test in [test_composition.py](../../tests/python/api/test_composition.py) for each new composition helper.
