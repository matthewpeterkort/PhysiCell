# MDCK island mechanics

Edit [experiment.yaml](experiment.yaml) to change the shared model, starting
population, controls or measurements. This is a retrospective comparison with
[Saraswathibhatla, Galles and Notbohm (2020)](https://doi.org/10.1038/s41597-020-0540-5).
The [progress log](../../../docs/epithelial-mechanics-progress.md) explains why
the experiment remains open.

## Prepare a native input

Install the `islands` extra. Save the authors’
[low-density](https://doi.org/10.6084/m9.figshare.12158757.v1) and
[high-density](https://doi.org/10.6084/m9.figshare.12158784.v1) ZIP files in
`build/epithelial/S1/raw`. There is no need to extract them. The adapter
verifies the size and published MD5 before reading a frame.

```sh
study=examples/epithelial_mechanics/mdck_islands
cache=build/epithelial/S1
PYTHONPATH=python python "$study/experiment.py" "$cache/raw" low island01 17 "$cache/opening.yaml"
```

Use `high` for the second density. The protocol lists the islands and seeds.
Append `--experiment "$study/experiment.yaml#half_step"` to refine both
mechanical and diffusion timesteps. The other controls are `flat_recruitment`
and `no_crowding_drag`. Each selection is independent.

Stage the resulting input in your ARC home directory. From the checkout on
ARC, use the [GPU runner](../../../scripts/arc/run.sbatch) with the path to
that input. Set `PHYSICELL_EXECUTABLE` to reuse a verified binary.

```sh
RUN_ROOT="$HOME/physicell-runs" sbatch scripts/arc/run.sbatch "$HOME/opening.yaml" --snapshots on
```

## Compare independent opening measurements on development islands

Use the baseline command above for the same density, island and seed. Keep
that file and prepare separate inputs with `--coating`, `--opening-loads`,
and both options together. For example, once both measurements are available
for high-density island01, prepare the joint control with

```sh
python "$study/experiment.py" "$cache/raw" high island01 17 "$cache/joint.yaml" \
    --coating "$cache/high-island01-disk.yaml" \
    --opening-loads "$cache/high-island01-loads.yaml"
```

Both options require the shared baseline and islands 01–03. Each file is a
YAML mapping with `density`, `island`, and nonempty text for `source` (record
ID and version), `method` (registration and conversion) and `uncertainty`
(including units). The generated YAML records these fields and the file's
SHA-256 in comments. Retain the originals. Review independence before use.
Keep scored traction and stress maps and later images out of these inputs.

- The coating file adds `coating_disk` with exactly `center_x_um`,
  `center_y_um` and `radius_um`. Register it to the image coordinates used
  by the baseline, with x along columns and y along rows, counting pixel
  centers from one. Use this control only if a circular approximation is
  justified. It leaves the sheet geometry and exterior ligand fraction fixed.
- The load file adds `time_min: 0` and an `opening_loads` list. For each
  registered cell in baseline order, copy its exact `position_um` triple
  from `initial_conditions.cell_positions.cells` and supply a nonnegative
  numeric `plate_traction_pN`. This is the basal force capacity before fiber
  recruitment. A net force vector or a traction in Pa cannot supply it
  directly. Document the independent mapping to each cell.

The disk alone changes both equilibrium seeding and the subsequent target.
Compare the load-only and joint runs to vary the disk with identical opening
loads. Compare each against its counterpart without supplied loads to test
initialization at fixed coating. The supplied loads relax toward the existing
target with the same 2 min time constant. Cell types, headings and kinetics
stay fixed. Inspect exposure, loads, exterior motion and reconstructed stress
at 0, 10 and 170 min before the [locked evaluation](../../../docs/epithelial-mechanics-progress.md#locked-evaluation).
Keep both island04 movies out of these controls.

## Interpret the output

The first phase image supplies estimated cell centers and areas. The first
archived mask sets the centroid and area of the initial sheet. The adapter
estimates the coating as an equal-area disk. The actual ligand boundary,
initial polarity, strain mixture and kinetic coefficients are uncertain.
The model uses volume divided by the assumed 5 µm height as a proxy for
plate area in the division rule. It does not measure live crowding through
that rule.

The engine updates contact geometry, coating-dependent traction, basal
force allocation and motion. `sheet_substrate_reaction_pN` is the net
horizontal force per cell at the saved instant. Inward contractile pairs
can deform the gel even when their net force is zero. Comparing to the
microscopy maps also requires placing those pairs and applying the authors’
sampling and stress inference. The [comparison specification](../../../docs/epithelial-mechanics-plan.md#decide-what-counts-as-reproduced-before-viewing-predictions)
describes the scoring.

For the [3D sheet view](../../../docs/user-guide.md), use
`finite_voronoi.radius_um` from the resolved input. The engine evolves
a planar sheet. Rendered height comes from volume and footprint area.

The [edge figure](https://github.com/matthewpeterkort/PhysiCell/blob/5477c55499996a1c2fd7dcbb0b339c705e8b3e2b/examples/epithelial_mechanics/mdck_islands/results/s1-masks.png)
shows the first phase image of each island. Cyan traces the authors’
`domain.tif`. Orange traces the phase estimate, which uses that mask to
identify exterior background. The [original analysis](https://github.com/matthewpeterkort/PhysiCell/tree/5477c55499996a1c2fd7dcbb0b339c705e8b3e2b/examples/epithelial_mechanics/mdck_islands)
includes the plotting and calibration scripts.

## Verify the historical index on CPU

The historical verifier imports neighboring modules and reads the archived
tables. Restore them together from the repository root with

```sh
study=examples/epithelial_mechanics/mdck_islands
history=$(mktemp -d)
git archive 5477c55 "$study" | tar -x -C "$history"
python "$history/$study/verify.py"
```

This verifies the earlier 496 trajectories and 495 score records at the
index level. Recomputing those scores requires the original run cache.
The [locked 24-run evaluation](../../../docs/epithelial-mechanics-progress.md#locked-evaluation)
came later and requires its own inputs, snapshots and matched analysis.
