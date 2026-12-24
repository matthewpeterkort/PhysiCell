# Reproduce epithelial mechanics experiments on ARC

Start on `feature/epithelial-mechanics` with the two-density MDCK island experiment. Run the current engine first. Diagnose the earliest failure, fix its cause, and rerun the experiment. Advance only when the full comparison passes. Keep each success as a regression for the next study.

**S1 follow-up, 24 December 2026.** The user authorized tuning S1 only, after filling and testing mechanical gaps. This supersedes the no-fit instruction below for this phase. Preserve the original comparison at `415f62a`. See the [mechanics and calibration record](epithelial-mechanics-progress.md#s1-mechanics-before-calibration) for the split, assumptions and stopping rules.

## Instructions for a persistent session

> Execute this plan starting at the first unfinished study. You own data retrieval, study setup, ARC GPU jobs, analysis, implementation, tests and reruns. Follow AGENTS.md. Keep working through failures and across context resets. Save the evidence and the next command after each attempt. Use ARC GPUs for all simulations. Do not fit parameters, skip a failed study or claim success from a synthetic control. If blocked, finish all independent work on the active study and document the exact blocker. At handoff, report the strongest measured result, unresolved failures, active jobs and where to resume.

On startup read [AGENTS.md](../AGENTS.md), this file, and the latest entry in `docs/epithelial-mechanics-progress.md`. Create that log on the first execution. Inspect the working tree, saved comparisons and Slurm state before submitting anything. The starting engine revision for study 1 is `b53074b`. Preserve that comparison even if the working tree advances. For later studies start from the revision that passed the preceding study.

The requested experiment in each row defines the claim. A pass covers that experiment and its specified controls. Record which parts of the paper remain outside scope. The order follows the earlier priority of 1, 2 and 4, then the remaining studies in list order.

| Order | Original ID and source | Intervention and evidence required to advance |
| --- | --- | --- |
| 1 | S1 · [Saraswathibhatla, Galles & Notbohm, 2020](https://www.nature.com/articles/s41597-020-0540-5) | Low and high density MDCK islands. Compare collective motion, substrate traction and inferred stress together, as specified below. |
| 2 | S2 · [Bera et al., 2026](https://www.nature.com/articles/s41467-026-76793-w) · [Dryad](https://doi.org/10.5061/dryad.m37pvmdjf) | Weaken cell adhesion versus matched controls. Check the change in fluidity and rearrangement alongside the small change in cell shape. Use the authors' motion and morphology measures. Check source data first, then relevant tracks, segmentations and force measurements. Distinguish weaker attraction from less resistance to sliding. |
| 3 | S4 · [Puliafito et al., 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3271933/) | Follow expanding colonies into crowding. Compare cell area, density, motion and division over time, including the order in which movement slows and division arrests. Separate interior and edge cohorts as in the paper. |
| 4 | S3 · [Saraswathibhatla & Notbohm, 2020](https://doi.org/10.1103/PhysRevX.10.011016) · [related collection](https://doi.org/10.6084/m9.figshare.c.4945206) | Compare density and contractility perturbations with their matched controls. Score traction, cell shape and neighbor rearrangements jointly. Map files and time origins to figures first. Flag any S1 islands reused here and exclude them from claims of independent validation. |
| 5 | S5 · [Poujade et al., 2007](https://pubmed.ncbi.nlm.nih.gov/17905871/) | Release a stencil. Compare front displacement over time, velocity versus depth behind the front and division measurements. Check the intact sheet before release and any matched division controls. |
| 6 | S6 · [Wyatt et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4426437/) | Compare suspended sheets under imposed stretch with controls. Measure cell elongation, division angles relative to both cell and stretch axes, and tension relaxation over time. Verify the boundary displacement and reaction forces. |

## First execution · S1

The [paper, Table 1 and Methods](https://www.nature.com/articles/s41597-020-0540-5) describe a data set. The quantitative comparisons below are our proposed tests. Derive the observed density effects from the archived measurements. Do not assume their direction from another paper.

1. Retrieve [settings](https://doi.org/10.6084/m9.figshare.12221720.v1), [low](https://doi.org/10.6084/m9.figshare.12158757.v1) and [high](https://doi.org/10.6084/m9.figshare.12158784.v1). Resolve files through `https://api.figshare.com/v2/articles/{id}/versions/1`. Record file IDs, sizes, checksums and source versions. Verify downloads. The two ZIPs total about 3 GB. Check quota and available space before extraction. Cache outside Git, preferably off ARC home. Transfer only the inputs required by the GPU jobs.
2. Inventory all four islands per density. Inspect `domain.tif`, the phase images, `cell_displacements.mat`, `tract_results.mat` and `stress_results.mat`. Record axes, signs, units, valid masks, frame times and missing samples. Check one island against the authors' plots or analysis code before interpreting simulation errors. Displacements span consecutive images. Align them to the correct force frames and never invent a last displacement.
3. Build a study directory under `examples/epithelial_mechanics/mdck_islands/` with versioned source manifest, explicit YAML, Python loader, input generator, comparison code and rerun instructions. Keep large derived files in ignored storage. Reconstruct the first measured frame per island. Use the measured mask, cell count, positions and areas where resolvable. Check segmentation on images, document uncertainty and preserve any unresolvable quantities as unknown. Derive density from count per measured area. The plating concentration cannot determine that count.
4. Model MDCK II islands on a nominal 1 mm diameter circular adhesive pattern on a 6 kPa substrate. The mask was removed before imaging. Check whether the available surface rules actually confine cells to this pattern. A circular initial arrangement, a liquid footprint and a rigid box have different effects. Use the closest supported setup and record edge drift. Keep the same independently justified laws across densities. Record any measured group differences. Check division, loss and edge migration in the images before treating them as negligible.
5. Freeze the comparison below. Generate one full-size low and one high input using the first sorted island ID in each group. Run both on ARC with the original engine, saving every 10 minutes over the reported three hours. Verify actual timestamps from the files. Even if one field is unavailable, run and score everything observable. Preserve the baseline for all eight islands before changing mechanics, using the same analysis as for the final run.

### Coverage and first diagnostics

Maintain this table in the progress log with links to actual inputs, source evidence, results, uncertainty and remaining work. Split rows by arm and control when they differ. All rows start untested. S1-T and S1-S have known limitations in the existing outputs.

| ID and required distinction | Input → current path → observable | Decisive comparison and failure signal |
| --- | --- | --- |
| S1-G · low vs high density | Cell positions in µm and area in µm² → [initial cells](../src/io/input/initial_cell_csv.cpp) and [footprints](../src/simulation/mechanics/plate/footprint.h) → stable IDs, positions and projected area | Compare count, cells/mm², occupied area and edge displacement per island at the first frame and throughout. Check overlap, loss and spurious compression before interpreting motion. |
| S1-V · collective motion given G | Speed in µm/min, persistence in min, pair coefficients → [motility](../src/simulation/mechanics/motion/movement.h) and [contacts](../src/simulation/mechanics/contact/forces.h) → displacement over each observed interval | Compare RMS speed, mean radial velocity by radius and velocity correlation versus separation. Use valid in-mask vectors and valid pairs per separation bin. Inspect early transients and edge versus interior. |
| S1-T · substrate load and direction given G | Surface stiffness in kPa and spreading inputs → [plate API](../python/physicell/plate.py), footprint update and [snapshot](../src/io/snapshot/snapshot.cpp) → scalar `plate_traction_pN` | Compare RMS traction and signed radial traction by radius in Pa, including inward edge traction. Test the exterior noise floor on unmasked maps. A scalar load has no in-plane direction. Dividing by area cannot recover it. |
| S1-S · stress transmitted through the sheet given T | Measured or predicted traction vectors, domain and stress inference assumptions → matched monolayer stress reconstruction → in-mask stress tensor | Compare mean normal and shear stress profiles in the archive's units and check force balance and boundary assumptions. Stress inferred from traction is a consistency check, not independent evidence. Engine pressure is not this tensor. |
| S1-C · competing causes | Matched seed, positions and unrelated rates. Disable active motility, then separately change pair adhesion. Where division occurs, disable it in a separate diagnostic. | Compare early displacement, overlap, contact counts, cell count and edge flow with baseline. Check whether initial relaxation or growth alone drives apparent motion. Restore each setting and verify recovery. These are simulation controls. |

Use the reported motion sampling (48 × 48 pixel windows on a 12 pixel, about 7.9 µm, grid). The bead displacement analysis used 32 × 32 pixel windows at 8 pixel, about 5.2 µm, spacing. Check the actual output grids and filtering separately. Match spatial averaging, mask and time sampling on simulated fields. Validate any estimator based on cell centers against an image-based calculation on the same frames. Test radial signs with a known inward field and velocity with a rigid translation. Never feed experimental force or velocity maps back into a prediction scored against those maps.

### Decide what counts as reproduced before viewing predictions

Write a machine-readable comparison specification for each study before inspecting the baseline residuals. Include figure or file IDs, arms, controls, times, units, masks, bin edges, exclusions, replicate grouping, seed list, metrics, tolerances and how each limit was derived. Save its hash. Apply it unchanged to every engine revision. Correct demonstrable analysis errors transparently and rescore every revision.

- For S1 use each island as one experimental observation, preserving any shared batch structure. Show every island, both group means and high minus low. Retain full time courses and spatial profiles. Summarize simulations across a fixed seed ensemble within each island. Frames, grid points and random seeds do not increase the number of experimental replicates.
- Prefer published measurement uncertainty or a justified experimental equivalence margin. Where unavailable, propose a descriptive repeatability check using only the observations. For each metric, compute each island's RMS distance from the mean of the other islands in its arm over common valid bins and times. Take the median of these distances per arm as a reference scale. Compare the RMS distance of the simulated and measured arm means with that scale. For the density contrast use the same construction leaving out one island per arm across all combinations. Report component errors, signs and sustained deviations as well as RMS. Check that a density-blind prediction fails for any claimed density effect. If the data cannot distinguish it, mark the effect unresolved.
- This fallback is a project benchmark with four islands per arm, not a formal equivalence test. Inspect sensitivity to individual islands and segmentation. A zero or unreliable scale requires a justified measurement bound. Never widen a threshold after seeing a failure. Record any holdout before development and disclose any reuse. Repeated comparisons on the same islands establish retrospective agreement only.
- Require all specified arms, controls, intervals, field comparisons and resolved directions to pass together, with numerical and seed uncertainty small enough to preserve the verdict. A missing field, unverified critical input that changes the verdict, or unresolved required effect keeps the study open. Report a motion-only success separately. The final comparison must show measured, original and current results together with residuals.

## ARC execution and recovery

Follow the [ARC guide](arc.md). Use a separate ARC checkout or staged copy containing the exact local source, study files and generated inputs. The local branch may be unpublished. Verify revision and hashes, including uncommitted changes. Check quota, free space, CUDA architecture, Kokkos and writable shared storage before submission. Keep queued jobs' source, executable and inputs immutable. Reuse a verified matching CUDA executable for all input-only changes. Build incrementally for native changes. Compilation and analysis may use host resources. Run all simulations, including reduced tests, on ARC GPUs.

From the staged repository root, after setting `RUN_ROOT` to a quota-checked shared directory and `MODEL` to one generated input, use the following A40 template. If a verified executable is already available, set `PHYSICELL_EXECUTABLE` to its absolute path and skip the build block.

```sh
build_job=$(sbatch --parsable scripts/arc/build_cuda.sbatch)
build_job=${build_job%%;*}
echo "$build_job"
export PHYSICELL_EXECUTABLE="$PWD/build/arc-cuda/sm_86/fp32-32/project_gpu"
```

Wait for a successful build and check its log before running the next block. Verify that the snapshot format contains all fields needed for this attempt. Size capacity, time and memory from the pilot.

```sh
export RUN_ROOT="${RUN_ROOT:?choose shared output storage}"
test -x "$PHYSICELL_EXECUTABLE" && test -f "${MODEL:?choose generated YAML}" || exit 1
job=$(sbatch --parsable scripts/arc/run.sbatch "$MODEL" --snapshots on)
job=${job%%;*}
echo "$job $RUN_ROOT/arc-$job"
squeue --jobs="$job"
```

Record each ID immediately. While waiting, prepare analysis, inspect saved failures or verify inputs. On resume, recover the existing ID from the log and check the queue and accounting before resubmitting. For a finished job run

```sh
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 30 "slurm-$job.out"
cat "$RUN_ROOT/arc-$job/run.json"
```

Verify completion, zero exit code, time, cell count, snapshot integrity and actual GPU execution. Diagnose quota, build, scheduler, capacity and file errors separately from scientific failures. Use a unique output directory for each attempt. Preserve the evidence needed to rerun or resume. Never delete unrelated runs to free space.

## Repeat until the active study passes

1. **Find the first failure.** Plot the observed and predicted curves and residuals. Identify the earliest failing time, region, arm and intermediate variable. Check units, sign, sampling and initial state. Trace the resolved input through validation, packing, update order and downstream consumer. Halve the relevant timestep, refine spatial resolution where applicable and check material, cell and force balances. Separate numerical errors from experimental uncertainty.
2. **Discriminate causes.** Predict what two competing explanations imply for one intermediate. Run the smallest paired GPU case with matched history, seed and unrelated inputs. A wrong mask calls for an analysis fix. A measured starting count omitted from the YAML calls for a study fix. A violated limit calls for a simulator fix. If a necessary rate is unknown, seek independent measurements and bound its influence with labeled sensitivity cases. Keep every result. Do not choose the value that best matches the target.
3. **Prove a missing capability before extending the engine.** Show two physically distinct cases that existing state or outputs collapse. If the information already exists, expose it in the reader or snapshot. If dynamics require new state, document the governing law, units, assumptions, physical source and consumer. Follow [engine ownership](engine-architecture.md#where-to-change-the-code) and the repository skills. Keep paper-specific choices in editable study inputs. Avoid prescribing a density effect or a particular solver.
4. **Implement and test the smallest reusable fix.** Exercise Python and direct YAML, two distinct settings, an invalid input and the disabled case on the same executable. Verify the intermediate and the downstream effect, an independent numerical limit, conservation, timestep sensitivity and the existing behavior when disabled. For persistent state test initialization, division, loss, relocation, slot reuse and checkpoint restart. Review the diff and run relevant regressions. Record GPU time and memory at study scale.
5. **Return to the original failure.** Repeat the failing pair, the matched controls and the full study with the locked comparison. Reopen any new failure even if the headline metric improves. Save the new evidence and repeat from step 1. When the current engine passes without modification, preserve that result and proceed. Compare against stock PhysiCell under matched conditions before claiming a capability beyond upstream. Record any unsupported upstream readout explicitly.
6. **Advance one study.** Review the original methods and comparison specification for omissions. Rerun earlier studies affected by shared changes and resolve regressions before advancing. Archive the passing inputs, outputs and analysis. For the next row retrieve primary methods and data, expand its own coverage table, lock its comparisons, then run the newly established baseline on ARC. Represent a chemical perturbation by a physical change only with independent support for that mapping. Otherwise label it a hypothesis.

### Two candidate failures to investigate in S1

- **Edge motion.** Compare identical starting disks on a patterned and a uniform adhesive surface. Check adhesion or attachment at the edge, escape fraction and radial motion. If the pattern cannot affect attachment, test a reusable spatial adhesion input with physical coordinates and explicit exterior behavior. Trace its use through [plate attachment](../src/simulation/mechanics/plate/attachment.h) and motion. Check uniform and disabled limits. Do not pin cells to observed future boundaries.
- **Horizontal force.** Two equal contractile loads can have different directions. Inspect the actual pair and substrate updates for recoverable vector forces and a physical conversion to pN. If necessary, give the cell–substrate interaction its own force calculation and apply the corresponding reaction consistently to motion. Deposit force onto area with a conserved integral and report traction in Pa. Test a balanced inward pair, a rotated pair and zero coupling. As a synthetic unit check, 100 pN uniformly distributed over 100 µm² gives 1 Pa. Account for boundary reactions and avoid charging drag or active force twice. Compare reconstructed stress with the same assumptions as the paper.

Only investigate explicit deformable boundaries or junction dynamics if measured shape, contact or exchange behavior warrants them. For example, compare sheets with equal projected areas and different shared edge lengths. If contact length changes sliding or force transmission, demonstrate the effect and compare candidate representations on that case. Choose among vertex, Cellular Potts, phase-field or simpler approaches using accuracy, cost and lifecycle requirements.

## Durable handoff

Keep one row per attempt in the progress log, with the evolving coverage table and links to per-run manifests. Update before and after each submission, comparison and fix.

| Study / attempt | Status | Evidence and first discrepancy | Decision and next command |
| --- | --- | --- | --- |
| S1 / 000 | Unstarted | Baseline engine `b53074b`. No island runs yet. | Retrieve settings and both density archives. Check ARC storage. |

Each manifest records source and input hashes, executable hash, build flags, hardware, seeds, Slurm IDs, exact commands, output paths, analysis revision, plots and verdict per row. Keep large files out of Git. Save a short morning report with the last confirmed pass, outstanding failures, live job IDs and the next executable action.

If a result stalls, change the diagnostic or seek a different source of evidence. Do not repeat an identical failed run without a reason. If a required measurement, access permission or compute resource remains unavailable, record what was tried, the exact missing dependency, what would resolve it and which claims remain possible. Complete independent checks within the same study. Leave the study blocked and resume there when the dependency becomes available.
