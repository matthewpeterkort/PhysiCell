# Scratch-assay cell sheet

A standard two-dimensional multicellular migration example motivated by Ponce Bobadilla et al., [In vitro cell migration quantification method for scratch assays](https://doi.org/10.1098/rsif.2018.0709) (2019). The study imaged a 500 × 500 µm region of 769-P kidney cancer cell sheets every 30 minutes over 24 hours. Its six groups are engineered variants; this example does not yet represent any specific variant.

Edit `model.yaml` directly or load it with `physicell.Model.from_yaml`. It contains 2,000 initially placed cells and a 100 µm central gap. The gap width, regular positions, motility (0.5 µm/min), persistence (10 min), division rate (0.0004813522/min), and mechanical strengths are **synthetic starting assumptions**, not fitted measurements of the experiment. The paper's simulation uses an idealized 10 µm cell diameter; the example uses a spherical volume equivalent to that diameter. The current engine requires one inert substrate; cells do not consume or respond to it. No drug or chemical gradient is modeled.

The paper's observation is a microscopy-derived monolayer edge. `analysis.yaml` makes the field, initial gap, and raster spacing editable. `analyze.py` projects each cell as a circle and measures coverage within the **initial** gap, along with cells whose centers lie there. This is a useful numerical readout but not the paper's image segmentation or a measured biological result. In particular, isolated cells can cover part of the initial gap without the sheet having closed. The circular projection also ignores real cell shape.

To run with a compatible native executable from the repository root:

```sh
./project_gpu examples/scratch_assay/model.yaml --run-dir output/scratch --snapshots on --snapshot-format compact --capacity 8000
PYTHONPATH=python python examples/scratch_assay/analyze.py output/scratch --output output/scratch/gap.csv
```

For controls, run copies of the same input with `phenotype.motility.speed: 0` or the cycle transition rate set to `0`. Keep the seed and all other inputs fixed. These controls distinguish active migration from division and mechanical pushing; a zero-motility sheet can still move when cells push. Numerical behavior does not establish that the assumed kinetics or sheet morphology match 769-P cells.

The original paper reports an example dataset and analysis code, but its linked Bitbucket archive returned HTTP 410 and the published dataset host timed out during setup. Until the original image sequence or a verified replacement is obtained, this example is an executable numerical setup, **not a reproduction of the reported experimental curves**. No fitting was performed.

## First GPU check

On ARC, job array `11832402` ran the three inputs with the same starting cells and seed, using the same saved CUDA executable (SHA-256 `9bff72c1b3e3327adbb04dc35688f1a3e8e805802fca13187ba400bbddf69086`). Each simulation took under one second of engine time. At 6 h, projected coverage of the starting gap was 27.1% with movement and division, 1.6% with active motility disabled, and 24.5% with division disabled. At 24 h, the same values were 71.6%, 72.6%, and 41.0%; the no-motility case still moves through forces from proliferating cells. These are synthetic demonstration results, not a comparison with the experiment. The virtual walls and continuously dividing confluent cells may contribute to mechanical crowding; the paper's lattice model blocks moves and division into occupied sites. Whether the real sheet behaves like either model requires measured cell density and division histories.

Generate the two controls without editing code:

```sh
python examples/scratch_assay/controls.py --output /tmp/scratch-controls
```

Run each generated YAML with the same executable and capacity as the baseline. Local copies of this first run's snapshots and analysis are under `build/scratch-assay/`, including `controls.png` and one CSV per arm.
