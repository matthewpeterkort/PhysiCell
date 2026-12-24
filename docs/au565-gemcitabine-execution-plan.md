# AU565 gemcitabine research record

Reproduction remains open. The published population, lineage, reporter, and model outputs do not identify one validated parameter set. Numerical checks exercise declared mechanisms. They do not establish AU565 biology.

Edit the simulator inputs in [`experiment.yaml#au565-gemcitabine-series`](../examples/flat_well/profiles/pilot/experiment.yaml#au565-gemcitabine-series). Use the measurement and scoring code in [`scripts/au565`](../scripts/au565). `reference.py` checks digests for the population tables, duration workbook, lineage importer, and lineage workbooks. `compare.py` checks version 2 case receipts before it combines observations and predictions. The image threshold and completed-cycle measurements have direct tests in [`test_au565_images.py`](../tests/python/tools/test_au565_images.py) and [`test_au565_phase_diagnostics.py`](../tests/python/tools/test_au565_phase_diagnostics.py).

Read the [reproduction priorities](au565-reproduction-priorities.md) for the open scientific questions and acceptance checks.

Install the optional analysis dependencies with `python -m pip install -e '.[au565]'`. Check out the population and lineage sources at the revisions and paths in `scripts/au565/reference.py`. Extract the reference tables and plots with:

```sh
PYTHONPATH=python python scripts/au565/compare.py \
  --population DrugResponseModel.jl/data/AU565_round1 \
  --durations DrugResponseModel.jl/data/CCDurations.xlsx \
  --thmm tHMM --output build/au565-reference
```

To include predictions, pass a collected study directory or verified worker directories with `--run`. Complete case receipts are required. The result keeps observations and predictions separate and records the measured population, phase, lineage, and material-balance checks.

The original 2026 exploration is archived in [commit `b53074b`](https://github.com/matthewpeterkort/PhysiCell/commit/b53074b). It includes the readout definitions, tolerances, scorecard, calibration results, input exporter, replication probe, and held-out dose-transfer analysis. Its ignored simulator outputs are not in the current checkout. That work did not verify the original image sequence or analysis archive. It made no reproduction claim.
