# Expression bindings

[expression.fbs](expression.fbs) defines two independent tables in the `physicell_api` namespace. The caller selects the table for each buffer. C++ uses `flatbuffers::GetRoot<Table>` and Python uses `Table.GetRootAs`. The generated object types have a `T` suffix in both languages.

The [host adapter](../core/io/input/flatbuffers_config.cpp) reads each present YAML block into a generated object and converts it to the existing protein settings during model preparation. It can also emit a YAML mapping from an unpacked object. Ordinary YAML loading needs no binary buffer. The public `physicell.Model` API and device records are unchanged.

- `translation_activity` requires two positive rates in inverse minutes. The initial state is `on`, `off` or `stationary`. The daughter policy is `inherit` or `stationary`.
- `counting` requires an integer `initial_molecules` between zero and one million inclusive. Omitting the block disables counting. An explicit zero enables an empty counted pool.

Scalar defaults of `null` distinguish missing values from zero in both bindings. Missing scalars read as empty C++ optionals or Python `None`. The YAML loader enforces the required fields and ranges. The two policy strings are required on the wire.

Follow the [regeneration instructions](../../third_party/flatbuffers/README.md) after editing the schema. The generator uses `--gen-object-api` for both languages and `--scoped-enums` for C++. The check compares the generated files byte for byte.
