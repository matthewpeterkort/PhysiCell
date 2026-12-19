# Jain et al. 2012 external HCT-116 exchange prediction (frozen; source inaccessible)

## Access status

- Paper: Jain et al., Science 2012, PMC3526189.
- Supplemental target: `NIHMS419088-supplement-Database_S1.xls` (NCI-60 exchange).
- Independent check: published PMC file link returned an HTML page; NIH public bucket lists only XML/TXT/JSON; Europe PMC full-text/supplementary paths did not return the workbook (503/190-byte response).
- Classification: access issue, not missing evidence. Do not retry those paths unless a new local copy of Database S1 is supplied. No Jain target values have been inspected.

## Frozen question and prediction (before inspecting any future Jain HCT-116 values)

- Comparison: does the existing frozen HCT116 proportional-yield exchange model predict untreated HCT-116 lactate release from measured glucose uptake better than the stoichiometric 2.0 lactate/glucose baseline?
- Source/split: external independent NCI-60 study (Jain 2012); only untreated human HCT-116 (HCT-116) rows; no other cell lines, treated conditions, or duplicate/replicate well rows promoted to independent replicates. Use reported per-cell glucose consumption and lactate production rates (or convert only with reported cell count, volume, and time; record original units and conversion). Cross-assay transfer labeled because NCI-60 assay geometry/medium differ from Grassian/Barnes.
- Existing model: `lactate = 1.6499 * measured_glucose` (`output/tumor-biology/lactate/freeze.json`, Grassian 21% calibration, no refit). Simpler baseline: fixed stoichiometric `lactate = 2.0 * measured_glucose` (no fitted yield).
- Endpoints: (1) conditional lactate flux from measured glucose; (2) lactate/glucose ratio. Report absolute and signed errors by endpoint; no simultaneous prediction of glucose uptake.
- Weights/uncertainty: each compatible independent HCT-116 condition/aggregate row weighted equally; combine reported biological replicate SEM with propagated model glucose uncertainty; if Jain reports no SEM, use 20% relative tolerance declared here before inspection.
- Decision rule: pass only if (a) existing model absolute error is smaller than baseline 2.0 error on both endpoints and (b) error is within 2 combined SEM (or declared 20% relative tolerance if SEM absent). No parameter refit; preserve failure. If metadata lacks untreated HCT-116 identity, per-cell units/cell count/volume/time, or usable replicate/uncertainty information, mark incompatible and stop without fitting.

## Outcome of GPMM Table S3 reanalysis (new local data)

- Frozen manifest `examples/metabolism/gpmm_hct116_freeze.json` was saved before reading P46/P48/P49/P50/P65; Table S3 only, other sheets/cells ignored.
- Observed CO_HCT_116 exchanges (mmol/L/min): glucose -1.55119, glutamine -0.35379, glutamate +0.020639, glycine -0.0096549 (net uptake), lactate +1.99305.
- Verified labels/header/unit and core exchange sign convention; no missing/censoring; no replicate SEM or matched assay metadata; processed reanalysis of Jain, not independent replication.
- Diagnostic ratios: lactate/glucose1.28485 (frozen model1.64990 error0.365, stoich2.0 error0.715); glutamine/glucose0.22808 (Gaglio0.48673 outside bounds); glutamate/glutamine0.05834 (Gaglio0.16392 outside bounds; zero comparator error0.058); glycine net uptake -0.02729 per glutamine uptake opposite release sign. Assumptions/transfer failed; no pass/fail threshold, no refit, no engine promotion. Original Jain workbook remains inaccessible and is not retried.
