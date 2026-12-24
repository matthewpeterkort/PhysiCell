# Scratch-assay example

This synthetic 2D sheet is motivated by Ponce Bobadilla et al., [In vitro cell migration quantification method for scratch assays](https://doi.org/10.1098/rsif.2018.0709) (2019). The paper's 769-P cells were imaged over 24 hours. This example does not represent a specific engineered variant or reproduce its image analysis.

Edit [experiment.yaml](experiment.yaml) to change the native model, protocol, observation field, initial gap, raster spacing, or named controls. The config sets a 500 × 500 µm field and 100 µm gap. It keeps 10 µm grid spacing, 2,000 initial cells, and 30 minute snapshots. The motility, persistence, division, and mechanical values are synthetic. The rectangular grid retains the original ordered coordinates: 20 columns on each side of the gap and 50 rows. `experiment.py` expands the grid in memory and uses the existing `physicell.Model` API. It writes no source model or per-control files.

The observation projects each cell as a circle from its volume. It measures coverage and cell centers in the **initial** gap. Isolated cells can cover part of the gap without the sheet closing, and the circular projection ignores cell shape. One inert substrate is present because the native input validator requires it; cells do not consume or respond to it. The numerical settings are illustrative and are not fitted biological values.

Run a named arm and measure its saved snapshots from the repository root:

```sh
PYTHONPATH=.:python python examples/scratch_assay/experiment.py run baseline --output build/scratch/baseline
PYTHONPATH=.:python python examples/scratch_assay/experiment.py analyze build/scratch/baseline --output build/scratch/baseline/gap.csv
```

Use `no-motility` or `no-division` in place of `baseline` for the matched ablations. All records share the same seed and initial grid. The historical GPU run summary and original configuration are preserved in Git at [`b53074b`](https://github.com/matthewpeterkort/PhysiCell/commit/b53074b).

The original paper's image sequence and analysis archive could not be verified during the initial investigation. That historical revision records the available inputs, results, and blockers. These settings and readouts remain a numerical example, not a reproduction of measured curves.
