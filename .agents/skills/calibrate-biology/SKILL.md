---
name: calibrate-biology
description: Calibrate or challenge a PhysiCell mechanism against quantitative experiments. Use when selecting papers, fitting human tumor parameters, testing realism, resuming a biology goal, deciding whether to implement C++/Kokkos, or moving past an inconclusive result.
---

# Calibrate PhysiCell biology

Start with a prediction someone could check in a lab. Name the cells, condition, readout, time and units. Identify the simpler explanation and the observation that could distinguish it.

## Build an established process and test the combined system

Separate three questions on the feature map. Can the simulator express the published relationship? Which parameter values are supported for this assay? What does the combined simulation predict on untouched observations? Give each its own verdict.

- **Established process.** Identify the accepted relationship, source equations, domain, units, assumptions and limits. Cross-check independent primary evidence and distinguish a published approximation from general consensus. Show a specific behavior the current simulator cannot reproduce. If existing settings suffice, build a runnable example. Otherwise verify the published calculation in standalone Python against independent numerical cases, known limits and conservation, then implement the smallest opt-in native capability. Require explicit inputs for uncertain coefficients. A failure on one cell line does not by itself block a correctly scoped implementation.
- **Fitted parameters.** Calibrate only within the documented system. Keep illustrative and transferred numbers separate from supported defaults. A failed transfer stays failed. Do not invent an unmeasured biological mechanism to make an endpoint pass.
- **Combined prediction.** Extend one reproducible scenario per system. Keep a reference case with all compatible features enabled. Add an isolated case and disable the new feature in the combined case. Isolate interacting pairs when their sign, magnitude or timing changes. Keep geometry, starting state, units, schedules, seeds, readouts and sampling fixed across comparisons. Use distinct cases for mutually exclusive formulations. List any omitted features and why.

For metabolism, trace each substrate from extracellular amount through membrane exchange, intracellular pools, realized consumption and product release. Include boundary supply, sampling, growth, division and death where active. Count each flux once. Track unresolved sinks explicitly. Check non-negativity, unit conversions, competition for scarce substrate and oxygen-dependent coupling with the same cells and evolving fields. Verify the full time course. Compare Python, native, uninterrupted and checkpoint-resumed results across a perturbation. Recheck earlier endpoints after every addition and investigate regressions before claiming integration.

Use the combined output to choose the next feature. A passing isolated test is insufficient. A numerically verified combined simulation can still miss paper data. Record that discrepancy, the supported range and the next discriminating test. Do not delay building other supported parts while looking for a missing parameter.

## Run one comparison at a time

Respect the user's scope, pauses, restrictions and frozen tests. For an active multi-feature goal, keep making decisions until the scope is covered or every remaining option requires new input.

1. **Resume from evidence.** Check the current goal, the relevant row in `docs/plans/tumor-biology/feature-map.md`, the latest relevant result in `real-simul-record.md` and any in-flight job. Read only the relevant lines. A completed test supersedes an older plan to run it. Resolve conflicts by inspecting the inputs, command and saved output before relying on a result. Preserve the original forecast.
2. **Name the next test.** Keep one current task in the existing todo list. Specify the feature, input, script or query, rival predictions and decision. Prioritize the most important missing interaction in the combined case. Finish verification of an accepted change before starting a new feature. Avoid generic tasks such as “promote if justified.”
3. **Run it.** If evidence is missing, do a focused search. Otherwise freeze the comparison, run the smallest standalone Python test and inspect the result. A bibliography, a summary or a passing unit test alone leaves the scientific question open.
4. **Decide and advance.** Apply the outcomes below. Update the affected map row and record once. With a continuous goal, start the next runnable action without waiting for routine approval. Do not create another goal, background loop or duplicate job.

When using OpenCode, call `opencode_goal_progress` at a decision boundary with the result, artifact path and one executable next action. Keep the todo, map and checkpoint consistent. A resumed turn follows that action first. Skip unchanged recaps and full document dumps.

## Find evidence that can change the decision

Write down the missing quantity and what values would discriminate before searching. Check the existing source files first. For the untreated metabolism goal use its 2–5 primary human papers per lever. Count independent datasets, including contrary results. A reanalysis of the same samples cannot validate the original fit. Use reviews, citations, synonyms and repositories to locate primary tables, supplements and controls. Start the Python comparison as soon as usable data exist.

Check table headers, assay notes and instrument limits. Preserve the source and exact location, values in original units and denominator, conversion, method, biological and technical replicate counts, and error bar definitions. Label digitization and its uncertainty. Pair wells only when the protocol or sample IDs support it. Separate cell lines, treatments, tissues and geometries. Label every transfer and what it tests.

Keep source files in the project's experiment directory. Bound individual network requests and the whole download command. For example, use `curl --fail --location --connect-timeout 5 --max-time 30` for a small supplement. Check HTTP status and file signature before parsing. An HTML page with a spreadsheet name is a retrieval failure. Try a different official archive or deposited copy. Follow citations to a published reanalysis that exposes the same data, verify its transformations and count the original dataset only once. Then park an inaccessible source and execute the next ready comparison. Distinguish missing data from failed access. Do not bypass access controls or grant broad directory or network permissions.

If a unit, condition or control is missing, check the original methods, supplements and deposited data in one focused pass. Keep a supported ratio or bound if possible. If this still cannot decide the question, record the specific measurement that would reopen it and move on. A new search requires a different source or a new prediction it could change.

## Freeze and test in Python

1. Before fitting, save the comparison in the existing experiment manifest and summarize it in the map. Record source rows, what is known at prediction time, calibration groups, untouched test groups, any further reserve, readouts, replicate weights, baseline, error metric, tolerances and decision rule. Use a whole independent condition, time course or study. Keep related observations and technical replicates together. Distinguish a within-study holdout from independent replication. Justify thresholds from reported variation and resolution. Unknown uncertainty limits the claim.
2. Reproduce the baseline and the observation process in standalone Python. Match geometry, volume, timing, censoring, normalization and the integral of viable cells. Check units, sign, limiting cases, conservation and numerical convergence. Supplying measured glucose loss tests a conditional yield. Predicting both concentrations requires a glucose model.
3. Fit only identifiable parameters or products on calibration data. Change one assumption at a time and compare on identical inputs. Save equations, parameter values and provenance, sensitivity to uncertain inputs, command, seed and signed errors by condition with biological variation. Keep downloads and exploratory runs in the experiment directory under `output/tumor-biology/`. Retain reproducible scripts, small source tables and regression tests beside existing examples and tests.
4. Lock the candidate and its parameters before opening the held-out comparison. Compare both models on every required readout using the frozen rule. An aggregate improvement cannot excuse a failed required endpoint. If a result shapes a change, mark it as development data and require fresh evidence for the revised claim. Preserve prior failures and label retrospective checks.
5. Check that source, cell line, split, units, assumptions and numbers in the saved output match what the map and checkpoint say. Add a small regression test for an error that could change the decision. Label measured values, assumptions and fitted or inferred quantities separately.

## Decide what the data support

| Outcome | Action |
| --- | --- |
| Simpler model already meets the contract | Keep it. Save the supported range and a reproducible configuration, then advance. |
| A discrepancy points to a distinguishable mechanism | Test the smallest change on development data in Python. If variants fail alike, check their shared observations, units and assumptions before adding parameters. |
| A required prediction fails, is unidentifiable or lacks a clean test | Withhold that parameter or prediction claim. Retain verified, established capabilities. Run a discriminating test or defer the specific gap and address the next missing interaction. |
| A proposed calibration beats the baseline and meets the frozen contract | Record exactly which system and readouts passed. Verify the combined native simulation against the same observations. |

If a command fails, inspect the error and try a materially different recovery. Check existing outputs before repeating expensive work. An unavailable GPU can leave native verification pending while independent Python work proceeds. When no authorized test remains, report the precise blockers and use the goal's waiting or blocked state. Never mark unresolved work validated or keep cycling through unchanged papers, audits and plans.

## Bring a supported process into PhysiCell

Use [design-engine-features](../design-engine-features/SKILL.md) before the first engine edit. Identify the owner of each quantity and how it changes during a cell event. Review the resulting diff for feature logic that escaped into shared scheduling or lifecycle code.

Read the C++ and GPU skills in [AGENTS.md](../../../AGENTS.md). Follow [the engine layout](../../../docs/engine-architecture.md#where-to-change-the-code) and [fast iteration guidance](../../../AGENTS.md#fast-iteration). Keep field transport, cellular responses and simulated measurements separate. Preserve defaults. Wire typed Python configuration, YAML validation, name resolution and packing, shared Kokkos kernels, rule access and snapshot outputs as applicable.

For new state, specify and test initialization, division and inheritance, relocation, type change, ingestion, death, removal, reset and restart. Verify units, conservation, shared voxels, timestep refinement and relevant precision modes. Compare native and Python predictions on identical inputs, then rerun the frozen paper comparisons. Report numerical parity, calibration error and held-out error separately. Incrementally build only the affected targets. Record actual devices, commands, build, simulation and I/O times for the requested single-H200 and relevant multi-GPU checks. Keep failed checks visible. Advance once the combined case is verified. Keep a reproducible command and a small regression for the interaction.

## Keep a feature map for human review

Use the existing feature map and run record. Link to exact papers, manifest, scripts and outputs. Keep separate statuses for equation parity, coupled verification, parameter calibration and external prediction. Link each to the corresponding test or unresolved gap. Preserve superseded forecasts in the record.

- **Scope and mechanism.** Give the equation, human system, line, geometry, medium, perturbations, timing, DOI and figure or table. Distinguish proposed behavior from implemented configuration, kernel, lifecycle and checkpoint compatibility.
- **Tuning.** Include a parameter table with values, units, sources, transfer assumptions and identifiability limits. Show the frozen split, baseline, readouts, weights and tolerances.
- **Results.** Show prediction errors and uncertainty, mismatches, tested backends, reproduction command and any engine change warranted. List omissions, the next actionable test or exact reopening evidence. Correct obsolete next actions in related rows.
