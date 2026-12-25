# Configuration contracts

[Model](model.fbs) is the root for a concrete model. It includes [run controls](run.fbs), [cell definitions](cell.fbs), [plates and starting cells](plate.fbs) and [well settings](well.fbs). Cell phenotypes refer to [chemistry](chemistry.fbs), [replication](replication.fbs), [expression](expression.fbs) and [metabolism](metabolism.fbs). [Regulation](regulation.fbs) supplies shared regulators. [Common types](common.fbs) represent named entries and arbitrary metadata.

## Editing and generation

Edit the tables here. Run `make generate-flatbuffers` using the [pinned compiler](../../third_party/flatbuffers/README.md). Commit the [host headers](../generated/cpp/physicell_api), [Python bindings](../python/physicell_api) and [six editor schemas](../python/physicell/schemas) together. Run `python scripts/generate_flatbuffers.py --check` to compare all outputs byte for byte. The lint target runs this check when `FLATC` is set or `flatc` is on the search path.

The generator reads one declaration per line and passes the same files to FlatBuffers. Keep YAML identifiers and units case sensitive. Append new fields to retain wire order. Use `= null` for scalars, including flags and counts. A missing value then differs from false or zero. Vectors of key/value tables represent ordered mappings. Keep configuration defaults and inheritance in the public constructors and model preparation code.

The editor projection uses JSON annotations in trailing comments. An `editor` value selects the existing document and definition name. Referenced tables without an editor name expand inline. Field types determine the default YAML shape. Use `choices` for a parameterizable string policy, `nullable` for explicit null and `schema` for special authoring syntax. Plate labels describe the conversion from named overrides to native columns. The `@document` and `@definition` comments supply document roots and YAML-only rules such as parameter references and completeness checks. Continue a long directive with `// |` on the following line.

## Host boundary

The [native adapter](../core/io/input/model_config.cpp) binds a selected YAML record to a generated `ModelT`. The YAML document retains source locations, explicit empty lists, aliases and raw tokens for legacy coercions and diagnostics. Domain readers validate keys against FlatBuffers static reflection and apply semantic checks before packing the existing simulation records. Omitted metabolism inherits the parent's block. An explicit empty block clears it. No generated type crosses into a kernel or checkpoint.

The [Python adapter](../python/physicell/messages.py) projects validated settings into detached objects and restores editable mappings. YAML remains the authoring format. Resolve parameter placeholders before constructing a concrete model. A binary object captures typed values and cannot preserve every YAML spelling or comment. The public dataclasses keep their constructor defaults, methods and validation.
