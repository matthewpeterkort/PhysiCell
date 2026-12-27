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

The test-only capture executable visits the actual objects prepared by
`validate_model`. Each case passes through direct native YAML and a
Python-packed FlatBuffer. The paired tumor–immune model uses its Python
builder. The other full examples use Python's YAML binding. The test compares
both paths to the same reference.

The host check also verifies the contents of the trajectory archive. For
live replay on Linux, point `KOKKOS_PREFIX` at a Kokkos 5.3.1 Serial install
with libraries under `lib` and run

```sh
bash tests/fixtures/schema_migration/serial/check.sh
bash tests/fixtures/schema_migration/serial/check.sh PRECISION=fp64 SLOT_BITS=64
```

The script builds a temporary CLI with the repository's engine source list.
It stages a single synchronous execution space, host pages, Kokkos atomics
and stable sorting in a private source copy. It uses the SYCL make rules
for ordinary C++ compilation with the device compiler overridden. No device
code or production files are installed. To reuse an equivalent CLI, export
`PHYSICELL_GOLDEN_CLI` with its absolute path before running the host check.
Without that variable the live runs and checkpoint replay are skipped.
Record CUDA and SYCL separately on their respective hardware.

## Interpret differences

- `coverage.csv` enumerates v1 wire fields. The two witness columns name
  cases in `tests/python/schema_golden.py` or existing tests for the two
  retired metadata slots and the Study-only tables. The test verifies that
  the named cases actually supply the fields. The conversion columns describe
  migration intent. A supplied field alone does not establish a causal effect.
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

The maintenance function `schema_golden.record(directory, precision)` needs
both `PHYSICELL_CAPTURE` and `PHYSICELL_GOLDEN_CLI`. Use a clean reference
build and a separate output directory when investigating a discrepancy.
No test refreshes the committed references.
