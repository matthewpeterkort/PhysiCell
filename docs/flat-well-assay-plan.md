# Flat-well assay implementation plan

**Execution record.** W0 through W11 passed their software checks. W12 has a [runnable paired experiment](../examples/flat_well/README.md#reproduce-the-integrated-well-test), two compound controls and a short 25,000-cell capacity test. The full-scale time course, dose series and biological validation remain open. See the [results and handoff](well-progress.md).

The [drug-response integration plan](well-drug-response-plan.md) defines
the next implementation work and its evidence requirements. This document
covers the plate geometry, preparation and measurement details.

Reproduce the physical setup, treatment schedule, and measurements of a
published flat-well experiment through reusable inputs. The
[AU565 gemcitabine protocol](au565-gemcitabine.md) is the reference case.
The [flat-well runner](../python/physicell/assay.py) already prepares matched
dose and vehicle wells and summarizes whole-well counts.

The work below can begin alongside [intracellular chemistry](intracellular-chemistry-plan.md)
and [replication design](chemistry-replication-handoff.md). Use existing cell
behavior to verify assay plumbing. The paired biological prediction requires
the implemented mechanisms and independently constrained inputs.

## 1. Reconstruct the reference protocol

**Deliverable** A versioned assay configuration and a data import that
preserves the experimental units, plate layout, and replicate structure.

- Resolve the identifiers for each well, compound and vehicle, intervention
  and observation times, reported medium composition, starting count, and
  measured readouts. Record well area, working and exchanged volumes, and
  field-of-view bounds where the data support them. Record unknown values and
  any assumptions with their provenance in the configuration.
- Keep the physical protocol, biological cell profile, and observation
  setup as separate inputs. Use elapsed time from seeding in the engine and
  a declared offset for comparison to the dosing clock. Record whether a
  measurement sharing a timestamp with an intervention represents the state
  before or after that intervention.
- Start with untreated wells and one published exposure. Replace case-specific
  branching in the runner with configured conditions and matched controls.
  Represent each intervention by the time, affected medium, and concentrations
  or amounts of the affected species. Support a medium refresh with multiple
  compounds through the same event description.
- Verify that the imported observations retain the original experimental
  grouping and that the generated direct YAML and Python execution use
  equivalent inputs. Confirm that changing the protocol requires only input
  changes. [Reference data](https://www.synapse.org/Synapse:syn51239569)

## 2. Verify delivery in a well with measured volume

**Deliverable** A fixed-volume planar well with a tested mass budget and an
observable exposure schedule.

- Build or reuse a native binary from the current source and confirm its
  revision. Run the no-cell fixture that checks the field before and after
  a dose, partial refresh, and washout. The cached build used in the earlier
  smoke test left the field at zero. The
  [native regression](../tests/python/integration/test_metabolism_run.py)
  now checks the actual concentrations and passes on an FP32 SYCL CPU build.
- For a vertically mixed well, use the measured working volume and active
  area to derive the effective layer depth. Verify the numerical mesh volume
  against that input. The existing fixed-volume replacement applies
  `(1 - fraction) × C + fraction × C_fresh`. Compare the concentration and
  the implied amounts in fmol with an independent calculation. Verify that
  the chosen area represents the well, including any difference between
  the real footprint and the rectangular mesh approximation.
- Use an exact no-cell fixture with a uniform 2 µM bath and no loss. A 25%
  replacement with 10 µM gives 4 µM, and a subsequent full washout gives
  zero. Check the pre-event snapshot and the first post-event snapshot
  using the [native clock convention](chemistry-replication-handoff.md#timestep-and-phase-transitions).
  Compare restart immediately before and after the replacement to the
  uninterrupted trajectory. Duplicate application would give 5.5 µM
  instead of 4 µM.
- Expose the bath concentration and total amount per tracked species.
  Derive intervention deltas from verified before-and-after states when
  those states isolate the intervention. If the balance needs explicit
  event totals, record amounts added and removed at the event's native
  commit point. Check no duplicate dose across restart and check
  exchange with cells in a short coupled fixture.
- If a protocol changes working volume or measured transport disagrees with
  a vertically mixed layer, scope a separate transport change for volume or
  gradients. The first fixture tests the fixed-volume approximation
  explicitly. [Current geometry and medium schedule](settings-reference.md#assay-medium-schedule)

### Check whether the cells see the bulk concentration

Compare the well-mixed model against a one-dimensional vertical diffusion
reference before using the approximation for a new well or compound.
Use the same liquid depth, diffusivity, initial concentration, and
added or removed material. Put the cellular uptake flux at the bottom
boundary. Supply the actual gas or liquid boundary condition separately
for each species. Compare both the total amount in the well and the
concentration at the cells during dosing, depletion, and washout.

In a synthetic 2 mm column with diffusivity 0.03 mm²/min and a bottom sink
with coefficient 0.002 mm/min, the normalized mean and cell-surface
concentrations at 60 min were 0.944 and 0.904. Increasing the sink
coefficient to 0.02 mm/min gave 0.651 and 0.443. Both calculations closed
the material balance and agreed to four decimal places on 32 and 64
layers. These examples show why checks of bulk amounts alone can miss an
exposure error. The input values are illustrative and do not describe the
OHSU well.

Use measured depth, uptake, and diffusivity or their uncertainty ranges
for the assay comparison. Judge the difference by its effect on cell
exposure and downstream predictions. If it is material, couple a
depth-resolved field to the cells at the well floor and test that the
bottom flux matches the cells' uptake. Reuse the existing 3D field solver
where its boundary and exchange conditions suffice. Keep a measured
working volume, floor confinement, and finite medium supply in the model
when comparing the two geometries.

## 3. Reconstruct the population at dosing

**Deliverable** An initial state that matches the measured count, spatial
density, and phase mix at the start of exposure.

- Prefer simulating the reported pretreatment interval with the vehicle cell
  profile and existing coordinate or generated seeding. Check the resulting
  population at dosing against the measurements. Reuse a validated state at
  dosing as the common starting point for matched conditions if the restart
  format supports the protocol change. Otherwise rerun the same
  pretreatment with matched seeds.
- If the experiment must start from a measured distribution, extend
  initialization to accept a phase and elapsed time in phase per cell or a
  documented sampled distribution. Resolve phase names against each cell
  type. Preserve unrelated legacy seeds. Pass initial phase state through the
  existing seed record and its owner, and use the same path in Python and YAML.
- Verify that the initial snapshot and first step respect imported phase
  state, that initialization is reproducible, and that checkpoint replay
  produces the same dosing baseline. [Current seed initialization](../src/engine/setup/resident_population_setup.cpp)

## 4. Match microscopy and event measurements

**Deliverable** Tables that compare simulated and measured observations at
the same times and fields of view.

- Implement configurable field-of-view selection in Python using snapshot
  coordinates and stable IDs. Preserve raw per-field and per-well counts.
  Keep phase mapping, normalization, exclusions, and observation times in
  the assay configuration. Treat cells leaving a field separately from
  cells dying. For the OHSU reporter, aggregate the internal cycle states
  into its observed G1 and S/G2 bins.
- Reuse current snapshots and division events for the outputs they can
  represent. Add optional native capture of committed phase changes and
  death onset if precise durations and death events are required. Let the
  lifecycle owner emit one event at the transition with stable ID, time in
  min, and event type. Keep death onset and physical removal distinct.
  Verify event counts across division, restart, and slot reuse.
- Generate a comparison with the same control normalization and data
  grouping as the paper. Include phase occupancy, phase-duration
  distributions, divisions, and cumulative deaths where observations
  support them. Time points inferred from snapshots have the resolution
  of the snapshot interval. Test field boundaries, phase grouping, and
  exclusion handling on a small fixture.
  [Snapshot reader](../python/physicell/snapshot.py) ·
  [Lineage events](../src/simulation/population/lineage.h)

## 5. Verify reuse and assay-scale execution

- Run the same executable and input schema with a second cell profile,
  compound, or exposure protocol. Include a second compound and cell profile
  in the final reuse check alongside the mechanism projects.
- Measure runtime, output size, and sensitivity to timestep, mesh, and
  observation cadence on one full well before running a complete dose
  series. Run targeted native checks on CUDA and SYCL. Keep bulk comparison
  tables and select spatial snapshots where they are needed.
- Document the data and executable revision, configured inputs, seeds,
  and acceptance criteria. Compare untreated behavior and reserve a
  changed protocol for prediction with frozen parameters. If a matched
  exposure dataset is unavailable, record the comparison as pending a
  paired experiment.

The assay work is ready for the mechanism integration when it can load an
experimental protocol, verify actual delivery and starting state, and
produce comparable observations for runs with the current engine. Chemistry
and replication add the causal dynamics used for the predictive test.

## Published validation datasets

Use the same runner, schema, and readout definitions across the cases where
they apply. For each dataset, record which inputs are available, which
quantities were measured, and which conditions are reserved for prediction.

| Dataset | What it can test | Data still needed |
| --- | --- | --- |
| **OHSU and UCLA AU565 single-drug experiments** | Reconstruct the reference protocol and compare cell counts, observed G1 and S/G2 trajectories, and tracked phase durations and death where available. [Paper](https://www.nature.com/articles/s41467-023-39122-z) · [AU565 data](https://www.synapse.org/Synapse:syn51239569) | Confirm the per-well protocol details. Independent intracellular measurements are needed to constrain the molecular steps leading to the observed response. |
| **OHSU and UCLA HCC1143 single-drug experiments** | Test configuration reuse with a different cell profile and imaging cadence. The study includes gemcitabine, so the same compound mechanism can be used with cell-line-specific inputs. [Paper methods](https://www.nature.com/articles/s41467-023-39122-z) · [HCC1143 data](https://www.synapse.org/Synapse:syn51239126) | Confirm the starting-state and exposure metadata and which tracking readouts are available. Keep HCC1143 coefficients distinct from AU565 coefficients. |
| **HMS LINCS breast-cancer seeding-density screen** | Test the assay and analysis against another lab's plate layout, seeding densities, and dose curves. Dataset 20256 provides per-replicate cell counts and growth-rate inhibition values. Reserve a measured density for prediction where the model inputs and controls support it. [HMS LINCS data](https://lincs.hms.harvard.edu/hafner-natmethods-2016/) | Endpoints constrain the population response. An explanation of the density effect needs observations that distinguish crowding, nutrient depletion, or other mechanisms. |
| **Gemcitabine metabolism in pancreatic cancer cell lines** | Compare an intracellular chemistry configuration with measured active metabolite amounts. Use this as a separate model with the reported cell line and exposure. [Intracellular metabolism study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11022907/) | These measurements come from different cells and exposure conditions. AU565-specific rate and nucleotide measurements remain open. |

Start with a published vehicle and dose comparison. Then reproduce readouts
from a second lab using the same assay code. Separately verify the chemistry
with measured intracellular quantities and test the full model on a
condition held out from parameter selection. A passing code check or a
matched endpoint supports only the quantities the check actually measures.
