---
name: mechanistic-modeling
description: Design or review configurable PhysiCell mechanisms. Use for biological model choices, paper-based capability audits, study inputs, and questions about what an experiment can distinguish.
---

# Mechanistic modeling

Follow the [task contract](../../../AGENTS.md). Stay inside the current
task's goal, allowed paths, and size cap. If a dependency falls outside
that contract, stop and report it. Load
[design-engine-features](../design-engine-features/SKILL.md) only when
this task includes engine edits.

Start with a question a researcher can ask by changing one physical input.
Name the intermediate observation that would distinguish two explanations.
A paper can supply the question even when it leaves every rate unknown.

## Find the critical controls

Read the relevant methods, interventions, controls, and readouts. Follow
one change through the [model inputs](../../../docs/settings-reference.md),
the actual update, and the recorded output. Include a process when omitting
it would erase a distinction the researcher needs. Background discussion
alone does not put a pathway in scope.

For each critical link, show what the researcher changes, what carries
the effect, and where the result appears. Give the setting or file. Mark
approximations and gaps. Use the smallest action that resolves each gap.

| Finding | Action |
| --- | --- |
| An existing setting or combination expresses the intervention | Show a working example. Reuse the executable. |
| The law exists and a coefficient is unknown | Expose the input with units and mark the value unknown. Use a clearly labeled synthetic value for a numerical check. |
| Two relevant interventions or histories collapse to the same state | Demonstrate the pair. Identify the missing process, state, or coupling and the smallest reusable change. |
| The state exists but the researcher cannot observe the distinction | Expose the event or measurement. Keep sampling, reporter delay, and censoring separate from cell behavior. |
| An expected effect is absent, or a balance fails | Check the limiting case and trace the first broken update before adding biology. |

## Choose the level of detail the experiment needs

For processes inside cells and interactions between cells, start with
the simplest model that preserves the requested interventions, shared
resource limits, and observable consequences. State what it averages
over and an experiment that would expose the approximation.

Follow the [metabolism example](../../../docs/settings-reference.md#biosynthesis-and-growth-coupled-demand).
It accounts for maintenance and limits growth by the available substrates.
For protein synthesis, a model could share translation capacity across
proteins, charge amino acids and energy once for actual production, and
track each protein's abundance and turnover. Model individual ribosomes
only if their behavior matters to the question. For signaling between
cells, use a local concentration field when the response depends on
exposure. Preserve contact or sender identity when the experiment
distinguishes them.

Before adding detail, name the intervention or observable that needs it.
Consider memory per cell, work per step, and update frequency at the
intended population size. If the tradeoff is unclear, compare the two
models on the smallest case that should distinguish them. Measure the
effect on the readout and the runtime cost.

## Admit a control only when it means something

- Define the quantity, compartment, units, admissible range, and how it
  could be measured. Give the reference for a ratio or probability.
- Explain the law, its assumptions, and when it fails. Trace sources,
  sinks, shared resources, and any memory through division and loss.
  A proposed coupling can be a labeled hypothesis. Name an observation
  that could rule it out.
- Separate evidence for the process from evidence for a value. Record
  the source, conditions, conversion, and uncertainty of borrowed values.
  Keep example values out of engine defaults. Never invent a coefficient
  to absorb an unexplained difference.
- If two controls have indistinguishable effects on the current readout,
  name a measurement that separates them. Preserve independent physical
  interventions even when the endpoint alone cannot identify their rates.

## Finish the requested biological effect

Trace the path from the public input through the intermediate state to
the transition that changes later simulation behavior. Identify the code
that consumes the transition and the output that proves it happened.
Call a path that ends at an intermediate readout observation-only.
Report any reduced coupling or downstream transition that remains open.

For example, if apoptosis should kill a cell, trace an enabled model
through pore formation, caspase activity, commitment, and death. Verify
that commitment is consumed once and changes the live population. Keep
a matched control with the upstream trigger blocked and a control with
execution disabled. Use labeled numerical inputs when measurements are
missing. Prove the transition in a direct test and its consumption in a small
integration case. Scale to a full well when the question concerns
the configured population response.

## Verify the distinction and stop

Predict the intermediate change before running the smallest paired control.
Hold unrelated inputs and the seed fixed. Check the disabled case, an
independent limit, and the relevant balances. For engine changes follow
[design-engine-features](../design-engine-features/SKILL.md).

For example, in the [synthetic well](../../../examples/flat_well/study.yaml#controls),
closing the membrane prevents drug entry. Blocking activation still lets
parent drug enter. Both can give zero active metabolite. Inspect intracellular
parent drug to tell them apart.

For an audit, report each working control or the smallest case that exposes
a gap. For implementation, verify the requested controls that fit this
task. Report what ran, the approximations, what remains unknown, and any
out-of-scope dependency. A numerical check supports a claim about the
configured model. It cannot establish that a paper's outcome is attainable
or that the mechanism operates in a particular line.

A paper citation alone calls for no comparison, parameter search, or fit.
When asked to explore a range, show all cases and what changes across them.
Treat comparison and parameter estimation as separate requests.
