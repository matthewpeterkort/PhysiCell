# PhysiCell configuration messages

[model.proto](model.proto) connects the run, cell, plate and well inputs.
Cell phenotypes reference metabolism, protein synthesis and intracellular
chemistry, including replication and regulation. [options.proto](options.proto)
defines the editor annotations and shared YAML types.

The host loader checks exact YAML keys, converts scalar values and maps
lowercase policies to enums. Its input view borrows the source document and
message during preparation. Host readers still resolve inheritance, units,
names and precision bounds before packing device parameters.

A missing metabolism block inherits the parent's settings. The
`MichaelisMentenList` wrapper preserves the difference between `uptake: []`
(an explicit clear) and missing uptake (invalid in a native metabolism block).
The YAML adapters unwrap sequence and dictionary messages. The reserved
`yaml_fields` message carries empty repeated fields, nulls and unresolved
inputs across serialization. It is never a YAML key.

The package name is `physicell.config.v1`. The virtual import root maps
`physicell_api/` to this directory. Use `import "physicell_api/expression.proto";`
in dependent schemas. Keep field numbers stable and reserve removed names and numbers.

- Host C++ includes `physicell_api/model.pb.h` from `src/generated/cpp`.
  The host packer copies settings into the existing device parameters.
- Python code can use `from physicell_api import model_pb2`.
  The public `from physicell import Model` API continues to read and write YAML.
  Use `model.to_protobuf()` and `Model.from_protobuf(message)` to exchange settings.
  For partial records, use `to_protobuf(mapping, message_type)` and
  `from_protobuf(message)` in `physicell.protobuf_config`. The Python wheel
  includes messages, type stubs and editor schemas.

## Build the native dependencies

From the checkout root, use CMake 3.22 or newer, a C++ compiler and pkg-config.
The [recipe](../../third_party/protobuf/versions.cmake) pins Protobuf 37.1 and
Abseil 20250814.1. It installs static position-independent libraries and protoc.

```sh
export PROTOBUF_PREFIX="$PWD/build/protobuf/install"
third_party/protobuf/build.sh
make -j3 check
```

For offline builds, set `PROTOBUF_CACHE` to the directory containing
`protobuf-37.1.tar.gz` and `abseil-cpp-20250814.1.tar.gz`. CMake verifies both
SHA-256 digests. Use `PROTOBUF_BUILD` for a separate build tree and
`CMAKE_BUILD_PARALLEL_LEVEL` to adjust parallelism. On ARC, export an absolute
prefix on shared storage before submitting jobs. The scripts also detect the
default installation above.

Existing installations can supply `PROTOBUF_PREFIX` directly. With it unset,
Make uses the system protobuf pkg-config entry and generation uses protoc on PATH.
The native wheel build inherits the environment. Ordinary builds use the committed
sources and require no regeneration.

## Change a schema

Use the Python environment with the project's Protobuf dependency installed.
Edit the message or enum in this directory. The generator derives YAML
properties, nested references, scalar inputs and policy names from the new
descriptors. [editor.json](editor.json) supplies editor-specific constraints,
descriptions, scalar unions and the study document surrounding named plates.
Keep the existing schema filenames and definition anchors for editor links.

```sh
make generate-protobuf
make check-protobuf
```

Commit the schema and both generated trees together. The check regenerates in a
temporary directory and compares bytes, including the package markers and all six editor schemas.
It also runs under `make lint`.
