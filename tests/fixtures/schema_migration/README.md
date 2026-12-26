# Configuration migration references

These fixtures freeze v1 inputs and short trajectories from the engine at
`37a700e`. Keep them fixed during migration. The full examples use their
original settings. The `short_*` variants reduce runtime or population in
memory. The other cases isolate specific mechanisms.

## Run the checks

From the repository root, with the usual host test dependencies installed, run

```sh
make -j3 check-schema-golden
make -j3 check-schema-golden PRECISION=fp64 SLOT_BITS=64
```

The capture executable visits the objects prepared by `validate_model`. Each case passes through direct native YAML and a Python-packed FlatBuffer. Paired examples use their independent Python builders. Both paths must match the frozen references.

For live replay on Linux, point `KOKKOS_PREFIX` at a position-independent Kokkos 5.3.1 Serial install
with libraries under `lib` and run

```sh
bash tests/fixtures/schema_migration/serial/check.sh
bash tests/fixtures/schema_migration/serial/check.sh PRECISION=fp64 SLOT_BITS=64
```

The script stages a temporary Serial CLI and Python extension using the repository's engine sources. It checks short-run trajectories, checkpoints, and both authoring paths for each paired example. You can reuse matching locally rebuilt executables by setting `PHYSICELL_GOLDEN_CLI` and `PHYSICELL_TEST_EXTENSION` before running `make check-schema-golden`. The host check skips execution when the test executables are unavailable.

## Interpret differences

- `prepared-*.json` stores counts, insertion steps and SHA-256 digests of
  semantic sections in declaration order. To inspect an affected section,
  run `build/fp32/schema-golden/capture yaml examples/metabolism/model.yaml /tmp/records`.
  The output uses hexadecimal floating point and omits object addresses and
  allocation details. Use the same host toolchain when diagnosing differences
  in sampled locations.
- `serial-*.npz` stores initial and final cells in stable ID order, fields
  in voxel order, observation schemas, units, totals and event files.
  Discrete values and labels compare exactly. Live continuous values use
  precision-specific tolerances. The lifecycle case also checks checkpoint
  continuation and rejection after changing the seed.
- `radial.xml` exercises the existing radial position converter.

The PCM2 tests replay these frozen references. Use a separate output
directory when investigating a discrepancy.
