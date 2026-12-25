# Configuration contracts

[Model](model.fbs) is the root for a concrete model. It includes [run controls](run.fbs), [cell definitions](cell.fbs), [plates and starting cells](plate.fbs) and [well settings](well.fbs). Cell phenotypes refer to [chemistry](chemistry.fbs), [replication](replication.fbs), [expression](expression.fbs) and [metabolism](metabolism.fbs). [Regulation](regulation.fbs) supplies shared regulators. [Common types](common.fbs) represent named entries and arbitrary metadata.

## Editing and generation

Edit the tables here. Run `make generate-flatbuffers` using the [pinned compiler](../../third_party/flatbuffers/README.md). Commit the [host headers](../generated/cpp/physicell_api) and [Python bindings](../python/physicell_api) together. Run `python scripts/generate_flatbuffers.py --check` to compare all outputs byte for byte. The lint target runs this check when `FLATC` is set or `flatc` is on the search path.

The generator reads one declaration per line and passes the same files to FlatBuffers. Keep YAML identifiers and units case sensitive. Append new fields to retain wire order. Use `= null` for scalars, including flags and counts. A missing value then differs from false or zero. Vectors of key/value tables represent ordered mappings. Keep configuration defaults and inheritance in C++ model preparation.

FlatBuffers attributes carry input constraints. Use `mandatory` for a field required in YAML and `allowed` for the accepted spellings of a string policy. The plate reader uses `coordinates`, `type_column` and `column` to identify coordinates, cell types and native override columns. The generator derives Python field bindings and C++ visitors from these same declarations.

## Host boundary

The [native adapter](../core/io/input/model_config.cpp) binds a selected YAML record to a generated `ModelT`. The YAML document retains source locations, explicit empty lists, aliases and raw tokens for legacy coercions and diagnostics. Domain readers validate keys against FlatBuffers static reflection and apply semantic checks before packing the existing simulation records. Omitted metabolism inherits the parent's block. An explicit empty block clears it. No generated type crosses into a kernel or checkpoint.

The [Python adapter](../python/physicell/messages.py) exposes editable YAML keys over the generated object graph. Use [generated classes](../python/physicell_api) directly for specialist settings. Python checks the structure and C++ validates engine semantics. Resolve parameter placeholders before constructing a concrete model. Binary buffers preserve typed values but lose YAML comments and scalar spellings.
