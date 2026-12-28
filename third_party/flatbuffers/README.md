# FlatBuffers C++ runtime

PhysiCell vendors the upstream `include/flatbuffers/` tree and [license](LICENSE) from [Google FlatBuffers v26.12.11](https://github.com/google/flatbuffers/archive/refs/tags/v26.12.11.tar.gz).
The release archive has SHA-256 `e08a67d118193cde575ad720f8c153984cfa2309971343cf7196612e689cb301`.

The generated C++ tables use the header-only runtime during host model preparation. Keeping the headers and generated files in the checkout lets ARC and CI compile this code without installing FlatBuffers, running CMake or pkg-config for it, or linking a serialization library. The Python package declares its own runtime dependency.

## Regenerate the bindings

From the repository root, use `flatc` v26.12.11 on the search path or set `FLATC` to its executable path.

```sh
python tools/codegen/generate_flatbuffers.py
python tools/codegen/generate_flatbuffers.py --check
```

For a sandbox without access to upstream archives, place the pinned Linux x86-64 release zip at
`build/flatbuffers/archives/flatc-26.12.11-Linux-x86_64.zip` or the pinned source tarball at
`build/flatbuffers/archives/flatbuffers-26.12.11.tar.gz`. The installer verifies the same hashes
for cached and downloaded files. Use `FLATC_ARCHIVE_DIR` to select another cache directory.

For a version update, replace the header tree and license together, update [VERSION](VERSION), the archive details and Python dependency, then regenerate with the matching compiler. Review the [schema](../../src/schema/README.md) and generated files together.
