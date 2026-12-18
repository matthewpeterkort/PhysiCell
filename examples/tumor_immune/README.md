# Tumor–immune example

This short model starts tumor cells, T cells, and macrophages from the bundled [position CSV](cells.csv). The [rules CSV](cell_rules.csv) configures their responses to substrate concentrations. The model runs for 0.5 simulated minutes.

From the repository root, use the built simulator to validate and run the example.

```sh
./project_gpu --validate examples/tumor_immune/model.yaml
./project_gpu examples/tumor_immune/model.yaml --run-dir output/tumor-immune --snapshots on
```

See the [user guide](../../docs/user-guide.md) for builds and snapshot analysis.
