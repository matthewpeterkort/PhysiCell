---
name: calibrate-biology
description: Calibrate or challenge a PhysiCell biological mechanism against quantitative experiments. Use for new cell behaviors, selecting human tumor parameters, testing realism, or diagnosing mismatches between simulations and measurements.
---

# Calibrate PhysiCell biology

Start with a prediction someone could check in a lab. Name the cells, perturbation, readout, time and units. Ask what measurement would distinguish the proposed mechanism from a simpler explanation.

## Find evidence before choosing numbers

Search broadly across independent groups. Combine the tissue and cell line, synonyms for the mechanism, the measured quantity, its units, and the assay. Follow citations in both directions. Look for replication failures, controls and conflicting conditions. Use reviews to find primary work. Follow data availability links to supplements and public repositories. Check the authors' tables and instrument specifications before reading values off a plot.

Prioritize the human system the user wants. Keep patients, explants, cell lines, monolayers and spheroids distinct. A paper and a reanalysis of its dataset count as one experiment. Group comparable experiments before combining estimates. Use experiments in other systems to test a mechanism or a clearly labeled transfer assumption.

Keep a compact record under `output/tumor-biology/<feature>/` or the existing experiment directory. Save source files separately from temporary Python scripts and results. Include the following information for each usable measurement.

- DOI or stable URL, figure or table, dataset version and exact rows or sheet.
- Cell source, culture geometry, medium, perturbation, timing and sampling method.
- Values in original units, denominator, conversion, detection limits, biological and technical replicate counts, and what the error bars mean.
- Whether each value was measured, digitized, inferred by a model, fitted here or assumed. Note missing inputs, exclusions and which quantities the experiment can constrain.

Keep searching while another source could resolve a disputed input or provide an independent test. Start computing as soon as a comparison is possible. A large bibliography alone cannot settle a parameter.

Check the original table headers and notes against the figure. Match wells across assays only when sample IDs or the protocol establish pairing. Otherwise compare group means and preserve each group's spread. If values cluster at a meter limit, verify the instrument range and repeat the calculation over plausible values near that limit.

## Decide what would count as a match

Choose a baseline, the proposed change and the error that would matter for this experiment. Use reported variation and measurement resolution to justify a tolerance. Where uncertainty is unknown, report the error and sensitivity and leave the verdict open.

Reserve a whole treatment, size, time course or independent study before fitting. Keep technical replicates together. Record what is available at prediction time. A prediction that uses measured glucose loss as an input tests lactate yield. Predicting both concentrations requires starting conditions and a glucose model. Label these separately.

Recreate the observation. Match the sampled volume, section, sensor response, timing and normalization. Check field concentration against amount, rate against accumulated change, and cell counts against the time integral of viable cells. Treat a value near a detection limit as uncertain. Preserve the distinction between a direct measurement and a fitted curve.

## Iterate in Python

1. Reproduce the baseline with the smallest standalone Python calculation. Check units, limiting cases, conservation and convergence before fitting. Compare with saved engine output where available.
2. Estimate only parameters the data can distinguish. When two parameters enter as a product, fit the product or obtain a separate measurement. Bound uncertain inputs with evidence and show how they affect the answer.
3. Fit the calibration conditions jointly. Plot or tabulate signed errors by condition and time. Change one assumption at a time. Test the same observations, units and error measure for each candidate. Keep a run record of inputs, seeds, results and the reason for the next change.
4. Freeze the equation and parameter set. Run the reserved comparison once. If its result guides another change, relabel it as development data and seek a fresh test. Keep failed predictions visible.
5. When several variants miss in the same way, test their shared assumptions. Check the source data, assay geometry, measurement model and numerical implementation. If multiple mechanisms still explain the data, identify the measurement that separates them. Report the supported range of use.

## Bring the result into PhysiCell

If an existing setting can express the result, use it. Keep fitted values and assay-specific assumptions in a reproducible example. Promote a new mechanism when the comparisons justify it or the user requests an experimental implementation. Label the evidence for each claim.

Follow [the engine layout](../../../docs/engine-architecture.md#where-to-change-the-code) and [fast iteration guidance](../../../AGENTS.md#fast-iteration). Use typed Python config, YAML validation and the shared Kokkos implementation. Keep field transport, cellular responses and simulated measurements separate. For new state, check initialization, division, removal, restart and saved outputs.

Compare the native output with the Python calculation on the same inputs. Report numerical agreement, calibration error and independent prediction error separately. State which backends and devices ran. Leave a short reproduction command, the sources beside the example, and the consequential mismatches. Keep exploration scripts and raw downloads out of the package.
