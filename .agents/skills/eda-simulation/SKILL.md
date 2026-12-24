---
name: eda-simulation
description: Compare a specified PhysiCell simulation with experimental observations on explicit request. Use for a bounded study comparison or investigation of a named discrepancy.
---

# Compare a simulation with measurements

Follow the [task contract](../../../AGENTS.md). Stay inside the current
task's goal, allowed paths, and size cap. If a dependency falls outside
that contract, stop and report it.

Identify the requested readout, conditions, and stopping point. For a
question about which mechanisms a study needs, use
[mechanistic-modeling](../mechanistic-modeling/SKILL.md) alone.

1. **Fix the comparison.** Separate protocol and independently sourced
   inputs from the outcomes to check. Record units, time zero, controls,
   replicates, and any missing inputs. Define agreement from measurement
   uncertainty or report the differences without a pass threshold.
2. **Check the measurement.** Trace a raw observation through sampling,
   reporter conversion, exclusion, and normalization. Apply the same
   definitions to the simulated output. Preserve missing and flagged data.
3. **Run the requested cases.** Use the [study guide](../../../docs/well-study.md)
   to retain the inputs, revision, backend, seeds, and readouts. Label
   synthetic runs as exploratory. Keep the original observations fixed.
4. **Report and stop.** Show controls and discrepancies with their limits.
   If asked to investigate, test the earliest difference that separates
   competing explanations. Fix a demonstrated implementation error within
   scope and replay its control. If the evidence cannot distinguish causes,
   name the measurement that would and leave the cause open.

A mismatch alone justifies neither a new mechanism nor an extended search.
Never select a seed, coefficient, or observation rule for closer agreement.
Parameter estimation requires a separate explicit request, defined training
data, and independent evaluation.
