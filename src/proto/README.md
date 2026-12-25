# PhysiCell configuration messages

[expression.proto](expression.proto) defines the two protein production blocks in the pilot.
The YAML loader validates their keys against the message descriptors, checks numeric
bounds at the selected precision and maps the existing lowercase policies to enums.
An omitted `translation_activity` disables switching. A present `counting` block
requires `initial_molecules`, including when the count is zero. The surrounding
protein synthesis and chemistry settings still use the existing readers.

The package name is `physicell.config.v1`. The virtual import root maps
`physicell_api/` to this directory. Use `import "physicell_api/expression.proto";`
in dependent schemas. Keep field numbers stable and reserve removed names and numbers.

- Host C++ includes `physicell_api/expression.pb.h` from `src/generated/cpp`.
  The host packer copies settings into the existing device parameters.
- Python code can use `from physicell_api import expression_pb2`.
  The public `from physicell import Model` API continues to read and write YAML.
  The Python wheel includes messages and type stubs.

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

```sh
make generate-protobuf
make check-protobuf
```

Commit the schema and both generated trees together. The check regenerates in a
temporary directory and compares bytes, including the package markers.
It also runs under `make lint`.
