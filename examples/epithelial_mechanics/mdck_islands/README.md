# MDCK island mechanics

This is a retrospective comparison with the eight density islands in
[Saraswathibhatla, Galles & Notbohm (2020)](https://www.nature.com/articles/s41597-020-0540-5).
The [original data](https://doi.org/10.6084/m9.figshare.c.4945206) include phase
images, displacement, traction and inferred monolayer stress. The contractility
interventions are outside this density experiment. **S1 has not been reproduced.**
See the [study report](../../../docs/epithelial-mechanics-report.md), [comparison specification](scoring.md),
[progress log](../../../docs/epithelial-mechanics-progress.md) and [run manifest](results/manifest.json).

![Measured trajectories compared with the two disk baselines, sheet and relative drag](results/s1-current.png)

[Residuals](results/s1-current-residuals.png) use the same islands and timesteps.
The original and reseeded disk series both use engine `b53074b`.
The two sheet series use the same revised positions, preferred areas,
pattern, exposed edge drive and area-dependent propulsion. Only the last
has resistance to relative motion. The [center crops](results/s1-geometry.png)
show the geometry change. The [edge crops](results/s1-masks.png) show
why the initial cells were estimated a second time.

## Inputs and assumptions

| Quantity | Evidence and implementation |
| --- | --- |
| Sampling | [Source manifest](sources.yaml). MDCK II, nominal 1 mm collagen pattern on 6 kPa substrate. Each of four islands per density has 18 images, 10 min apart. The observed interval spans 170 min. The `final.json` at 170.1 min on the original 0.1 min step lies beyond the last measured frame. |
| Starting geometry | Phase-contrast images and the authors' masks. [Segmentation](segment.py) finds dark basins in smoothed, background-corrected log intensity. Cell counts, areas and centroids are estimates. The fixed threshold and two alternatives are in [comparison.yaml](comparison.yaml). The [authors' settings](https://doi.org/10.6084/m9.figshare.12221720.v1) give the pixel pitch. Estimates from successive masks do not track births or deaths. |
| Shape and volume | Per-cell volume equals segmented area times 5 µm, borrowing the authors' assumed thickness for stress inference. The actual cell heights and stress-free areas are unknown. Equal height limits preserve the starting disk area. The new model treats that area as preferred and computes an independent deformable region. |
| Geometry control | [Original model template](baseline.yaml) uses existing disk forces. The free sheet has no wall at the initial mask. The [confinement control](boundary.yaml) allows centers only in bins touched by the starting mask or containing a seed. This is an upper-bound intervention on movement of centers. The real adhesive pattern is unavailable, and the sheet can extend beyond that numerical boundary. |
| Growth and motion | The fixed-count limit disables division and death. The positive division diagnostic borrows an illustrative rate from the synthetic scratch example. It assumes volume partition without growth. Motility speed, persistence and original contact coefficients also come from that numerical example. They are unmeasured for S1. A random direction is drawn on a motility event, so the initial transient lacks the actual culture history. |
| Sheet law | [Finite Voronoi controls](../../../docs/settings-reference.md#finite-voronoi-cell-sheets) and [numerical input](sheet.yaml). The 20 µm support is the rounded upper end of the 99th percentile distance from interior pixels to the nearest segmented center at time zero (12.5–19.5 µm across islands, sampled every 8 pixels). The shape index 3.8 is illustrative. [Huang et al.](https://arxiv.org/abs/2303.08276) motivate the model class. No S1 modulus or drag measurement was identified. |
| Mechanical scale | A [different epithelial closure study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3907253/) estimated a friction density of order 1 nN s/µm³. Multiplying by an illustrative 300 µm² and converting to minutes gives 5,000 pN min/µm. The numerical perimeter coefficient is drag divided by an illustrative 10 min response time. The area coefficient divides this again by 300 µm². These scales exercise the law. Common rescaling of both moduli and drag changes force while leaving trajectories unchanged. |
| Substrate | The scalar basal load uses the S1 stiffness with synthetic ligand values, strain, cell modulus, relaxation and initial load from the [spreading test](../../../tests/fixtures/wells/native/spreading.yaml). The exposed-edge hypothesis allocates at most the configured fraction of the load to unopposed propulsion. A scalar per cell cannot determine a subcellular force map. |
| Pattern | With `--coating nominal`, the nominal 500 µm radius is centered on the first image's area-weighted cell centroid. The fully coated interior and zero coverage outside are limiting assumptions. `--coating uniform` presents identical coating inside and outside, and `--coating image` uses an equal-area circle. Coverage modifies attachment rate and load. Here attachment and detachment rates are zero, so the edge drive changes through load. Cells can overhang the coating. |
| Load history | `--equilibrated-load` sets each cell's starting scalar load to the existing plate law at its initial area and coverage. The start of imaging followed many hours on the substrate. This is a sensitivity case with no measured preload. Kinetic constants stay fixed. It does not establish mechanical equilibrium in the sheet. |
| Cell size | With `--phase`, [phase.yaml](phase.yaml) controls the optical outline used for seeding. With `--image-support` the same 99th percentile rule applies separately to each island, using the occupied component on the first phase frame. [Per-island inventory](results/inventory.csv). The analysis always keeps the original mask, fields and comparison scales. |
| Active motion | `--constant-propulsive-stress` sets initial migration speed to the template speed times each initial area divided by the reference area in [measurement.yaml](measurement.yaml). This models constant force per initial area at fixed per-cell drag. The division control inherits the configured speed. The scale and law remain hypotheses. |
| Relative drag | For normal motion across a shared interface use the [hexagonal conversion](../../../docs/settings-reference.md#finite-voronoi-cell-sheets) and an order of magnitude of 100 Pa h, with 50 and 250 Pa h for sensitivity. [Independent viscosity study](https://arxiv.org/abs/2508.11518). Those values span other conditions. No S1 viscosity was inferred or fitted. |
| Scope | The original model, the repulsion-supported sheet and the active-edge sheet share initial geometry estimates, field, seed list and imaging schedule. All arms use the same numerical constants within each model. No search for best-fitting values was performed. |

## Rebuild the inputs

To audit this specific run without submitting anything, set `study` and
`cache` as below and run `python "$study/verify.py"`. It checks the
recorded source versions, case index, GPU receipts and score table
coverage. On the original workstation run `python "$study/verify.py" "$cache"`
to verify raw downloads, input models, source bundles and archived
trajectories and recompute all 495 comparison records from cached
metrics. A fresh simulation will have its own run identifiers and output
checksums. Keep its records separate from this historical audit.

From the repository root, use Python 3.12+ with the `islands` and `test` extras.
The example scripts import each other from this directory. Allow space for
both ZIPs (2.98 GB), extracted data, outputs and analysis. Keep this cache
outside the tracked source files.

```sh
export PYTHONPATH=python MPLBACKEND=Agg
study=examples/epithelial_mechanics/mdck_islands
cache=build/epithelial/S1
python "$study/archive.py" "$cache" --download
python "$study/segment.py" "$cache" --all-frames --workers 2
python "$study/segment.py" "$cache" --all-frames --workers 2 --phase
python "$study/measure.py" "$cache" reference
python "$study/inventory.py" "$cache" "$study/results"
python "$study/resolution.py" "$cache" "$study/results"
python "$study/audit.py" "$cache"
python "$study/force_audit.py" "$cache"
python "$study/orientation.py" "$cache"
python "$study/geometry_plot.py" "$cache" "$study/results/s1-geometry.png"
python -m pytest -q "$study/test_readouts.py"
```

Inspect the overlay for every island. The two pilot islands are the first
sorted IDs in each density group. The first baseline has one seed. The full
comparisons use all four islands in each arm and all three locked seeds.
The generator creates a new directory for every batch. Reuse the saved
manifest for resumed jobs, or choose a new batch name if inputs change.

```sh
python "$study/prepare.py" "$cache" pilot01
python "$study/prepare.py" "$cache" base01 --islands island01 island02 island03 island04 --all-seeds
python "$study/prepare.py" "$cache" sheetfull --sheet sheet.yaml --base-control repulsion --islands island01 island02 island03 island04 --all-seeds
python "$study/prepare.py" "$cache" edgefull --sheet sheet.yaml --base-control active_sheet --islands island01 island02 island03 island04 --all-seeds
```

To regenerate the last comparison use the same first-frame data for
the following four full batches. The original engine runs `phasebase`.
Build the updated A40 executable for the sheet cases. Additional batch
commands, checksums and build IDs are in [the manifest](results/manifest.json).

```bash
all=(--islands island01 island02 island03 island04 --all-seeds)
sheet=(--phase --sheet sheet.yaml --coating nominal --equilibrated-load --image-support)
python "$study/prepare.py" "$cache" phasebase --phase "${all[@]}"
python "$study/prepare.py" "$cache" reacharea "${sheet[@]}" --base-control active_sheet --constant-propulsive-stress "${all[@]}"
python "$study/prepare.py" "$cache" dragarea "${sheet[@]}" --base-control damped_sheet --constant-propulsive-stress "${all[@]}"
python "$study/prepare.py" "$cache" draghalf "${sheet[@]}" --base-control damped_sheet_half --constant-propulsive-stress "${all[@]}"
```

The [controls](controls.yaml) are overrides on the baseline. A sheet template
first disables both original pair forces. The `repulsion` control restores
the original repulsion to prevent near-coincident centers. The `active_sheet`
control additionally enables edge propulsion. `--controls` applies further
changes after `--base-control`. Use `--sensitivity` for the alternative image
thresholds or `--confinement coarse_um` and `--confinement fine_um` for the
hard center constraints. Only GPU runs with the original engine revision
`b53074b` establish the original baseline. Use the new executable for the sheet.

## Run and resume on ARC

Build with the [ARC guide](../../../docs/arc.md). Record the exact source
archive or commit and the binary hash before submitting anything. Transfer
`CACHE/inputs/BATCH` into the checkout as `BATCH`. For example, in the
staged ARC root with the verified A40 binary and the prepared edge cases, run

```sh
export PHYSICELL_EXECUTABLE="$PWD/build/arc-cuda/sm_86/fp32-32/project_gpu"
batch=edgefull
job=$(sbatch --parsable "$batch/batch.sbatch" "$batch")
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed
```

Use one A40 allocation at a time. Record the job ID before switching tasks.
`batch.sbatch` processes all cases sequentially. Its temporary directory is
removed on exit. Keep ARC persistent storage in the user's home directory.
Wait for COMPLETED and 0:0, verify the GPU in `results/JOB/device.csv` and
transfer the entire `results/JOB` directory to the local `CACHE/BATCH`.
Keep it on ARC until all dependent stress jobs and local checks finish.
On the original workstation verify results with

```sh
python "$study/recover.py" "$cache" "$batch"
python "$study/measure.py" "$cache" "$batch"
python "$study/compare.py" "$cache" base01
```

Repeat recovery and measurement for each batch before comparison. Recovery
checks the input manifest, model hashes and each tar's digest, then opens
the snapshot manifests. A failed run stays failed. Start a new named batch
after correcting the cause. Only a full cohort can go through `compare.py`.

### Stress reconstruction

The original disk run has no directional traction output. For a sheet,
we model net force on the support in overdamped balance. With no wall
reaction, the sum of sheet elasticity, pair forces and internal resistance
equals substrate drag minus active drive. Each pair force uses the original
velocity law times the same drag. The observation assumes identical drag,
one mobile cell type and unit pair affinity. When normal resistance is
enabled, reconstruct shared lengths independently using SciPy Voronoi
ridges, then solve the instantaneous linear balance from saved positions,
motility and exposed-edge forces. This readout advances no simulated time.
The [first-step comparison](results/one-step.csv) checks it against the GPU.
Project resultants to the bead grid
preserving force and first moment. Approximate bead windows and mean
smoothing with centered box filters. Do not use this calculation for the
wall cases. Use `loads.py` for alternative contractile distributions.

Export the grids locally. For a separate validation pass, add `--diagnostic`
to include measured traction. The simulator never reads those data.

```sh
python "$study/stress_batch.py" "$cache/grids" --export-grids "$cache"
```

In the ARC checkout, put this example under `analysis` and the exported
files under `analysis/grids`. Provide the repository's Python package in
`python` and a Python environment in `test-env` with NumPy, SciPy, PyYAML
with libyaml, jsonschema and tifffile. Submit the CPU **analysis** job
after the GPU job. The optional diagnostic flag must match grid export.

```sh
infer=$(sbatch --parsable --dependency="afterok:$job" --kill-on-invalid-dep=yes \
    analysis/stress.sbatch analysis "$batch" "$job")
sacct -j "$infer" --format=JobID,State,ExitCode,Elapsed
```

The solver follows the [authors' MATLAB inference](https://github.com/jknotbohm/Cell-Traction-Stress).
It dilates the image mask by six grid points, corrects net force and
torque, constructs triangles, removes three rigid modes, solves the
planar elastic system and interpolates stress to the archive grid.
Triangulation and interpolation can differ near individual junctions.
Validate against the archived stress components and profiles. The profiles
are a consistency test because they depend on the traction measurements.
The diagnostic job evaluates two assignments of the remaining contractile
load and validates measured forces in a separate right-hand side.

Copy the completed `stress-JOB` directories under the local cache, using
`infer01` for the original sheet, `infer02` for the active edge and
`force03` for the diagnostic pass. Then run

```sh
python "$study/compare.py" "$cache" sheetfull --stress infer01
python "$study/compare.py" "$cache" edgefull --stress infer02
python "$study/plot.py" "$cache" edgefull infer02 "$study/results/s1-edge.png" --overlay sheetfull infer01 Sheet --label "Sheet + edge drive"
python "$study/report.py" "$cache" "$cache/tables" reference base01 sheetfull:infer01 edgefull:infer02
python "$study/joint.py" "$cache" sheetfull edgefull
python "$study/coverage.py" "$cache" sheetfull edgefull --stride 4
python "$study/loads.py" "$cache" edgefull
```

`report.py` also accepts the other batch names from the progress log.
Pass a batch as `BATCH:stress_folder` if it has stress profiles and as
`dragstep:step` for the single-step audit. The `analysis_directory` entry
in the manifest gives the suffix or an empty string. Running the report
with all batches writes the [case index](results/artifacts.csv) and
[summaries](results/runs.csv) in addition to the large local table.
The full local `profiles.csv` stores each island, seed, time and bin. Its
interval readouts are labeled by the opening frame. The plots use interval
midpoints. Missing last velocities and unavailable force fields stay empty.

## Reproduce the later controls

Use the flags under `prepare` for each batch in [manifest.json](results/manifest.json).
The older sheet binaries did not all recognize the new optional fields.
Use the current binary for the current inputs. For the original disk
comparison keep the pinned `b53074b` executable. The [archive index](results/artifacts.csv)
contains per-case hashes for generated YAML, the input cell table and
the actual output archive. Each GPU allocation runs a single batch
sequentially, writes its results under the staged home directory and
removes its private job scratch on exit. Give full drag cohorts enough
time. The standard step took under five minutes and the half step just
over nine on an A40. Use `sbatch --time=00:18:00` for the half step.

The grouped analysis shares a single factorization for every set of
forces at the same island and time. In a staged checkout, after the GPU
jobs finish, use the corresponding Slurm numbers as `FULL`, `AREA`,
`HALF`, `SEG` and `CTRL`. Supply the identical measured sampling grids
to both jobs. No measured velocities or forces enter the simulation.

```bash
sbatch --cpus-per-task=8 analysis/stress.sbatch analysis dragfull "$FULL" \
  --also dragarea "results/$AREA"
sbatch --cpus-per-task=8 analysis/stress.sbatch analysis draghalf "$HALF" \
  --also dragseg "results/$SEG" --also dragctrl "results/$CTRL"
```

Copy the first grouped output to `$cache/draginfer` and the second to
`$cache/refine`. Follow the same convention for `phaseinfer`, `coatinfer`
and `reachinfer`. For the one-step `dragstep` cases, use `recover.py` and
`step_audit.py` only. For the full cases and controls run `recover.py` then
`measure.py`. Regenerate the checks and the comparison plots with

```bash
out="$study/results"
python "$study/edges.py" "$cache" phaseedge "$out"
python "$study/motion_audit.py" "$cache" "$out" phasebase reachfull dragfull dragarea
python "$study/step_audit.py" "$cache" dragstep "$out"
python "$study/dissipation.py" "$cache" "$out"
python "$study/compare.py" "$cache" dragarea --stress draginfer/dragarea
python "$study/compare.py" "$cache" draghalf --stress refine/draghalf
python "$study/score_plot.py" "$out"
python "$study/refinement.py" "$cache" "$out"
python "$study/profiles.py" "$cache" "$out" base01 phasebase reachfull:reachinfer/reachfull \
  dragfull:draginfer/dragfull reacharea:reachinfer/reacharea dragarea:draginfer/dragarea
series=(--baseline base01 --overlay phasebase - 'Reseeded disk' --overlay reacharea reachinfer/reacharea Sheet --label 'Sheet + drag')
python "$study/plot.py" "$cache" dragarea draginfer/dragarea "$out/s1-current.png" "${series[@]}"
python "$study/plot.py" "$cache" dragarea draginfer/dragarea "$out/s1-current-residuals.png" "${series[@]}" --residuals
python "$study/force_budget.py" "$cache" dragarea "$out" 17
```

Repeat the force budget audit for seeds 29 and 43. At each frame, hold
all predicted cell resultants fixed. The remaining scalar load can be
assigned to any balanced distribution within each cell's support. To test
whether it could account for the residual map, project the residual onto
its own unit direction. The required work against that field is the
integral of residual magnitude. The symmetric sampling filter acts on the
probe in the reverse calculation. Bilinear interpolation is a convex
combination of nearby grid values. For a balanced load, subtracting a
constant probe vector within each cell changes no work. Multiply the
load by a bound on the radius of the remaining vectors and sum across
cells. Any positive shortfall divided by mask area bounds the mean vector
error from below. An independent radial probe uses the outermost bin.
These bounds apply to the specified placement and imaging assumptions.
Exact map agreement is stricter than the primary binned tests.

For the final stress sensitivity, use the diagnostic grids and append
`--diagnostic --isolated-control` to the stress job for `dragarea`.
Copy its output to `$cache/dragpoles` and run

```bash
python "$study/stress_audit.py" "$cache" dragarea dragpoles "$out/dragarea" --isolated-control
```

Pairs pull inward, with equal and opposite forces. The ring uses four
axes. The polar case uses the migration vector and falls back to a ring
when it is zero. Each pair is clipped to the shared cell boundaries and
the coated part of the support. No pair is assigned on a segment missing
the coating. The first two cases use only load left after reserving the
edge allocation. For a separate projection sensitivity we use the
[approximately 250 nN total reported for an isolated MDCK cell](https://doi.org/10.1073/pnas.1011123108)
times the coated fraction, again reserving the existing edge allocation.
The simulated trajectories and net reactions remain fixed. This last
calculation tests whether that isolated-cell magnitude could explain the
maps. It does not establish a new force law for the islands.
