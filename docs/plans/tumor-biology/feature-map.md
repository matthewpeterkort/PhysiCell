# Feature map: untreated human tumor biology

Use this map to review each feature's mechanism, tuning, evidence, and unresolved
questions without opening every script. Update the relevant entry whenever a
parameter, equation, fit, or validation changes. Detailed commands and raw run
records remain in [real-simul-record.md](real-simul-record.md) and
`output/tumor-biology/`. The full metabolism build goal and lever queue are in
[metabolism-goal.md](metabolism-goal.md); the oxygen-adaptation subgoal is in
[adaptation-goal.md](adaptation-goal.md). C++/GPU promotions follow the in-repo
`modern-cpp` and `nsight-port-cpu-to-gpu` skills and `calibrate-biology`.

| Feature | Implementation | Calibration status | Best current validation | Next literature / tuning question |
| --- | --- | --- | --- | --- |
| 1. Cellular metabolism | `Metabolism` uptake + optional `Glycolysis`; `src/config/cell/metabolism.cpp`, `src/engine/metabolism.cpp`, `src/simulation/population/field_exchange.h` | HCT116 monolayer/multilayer kinetics calibrated by source studies; culture forecast frozen and failing; membrane prototype tested | Native matches equations to `<=1.3e-4 mM`; membrane prototype predicts 0.040 vs ~0.07 mM low-supply; misses Blondeel late lactate by 11.5 mM at day 11 | Get original replicate trajectories/well geometry; measure assay volume/evaporation, intracellular pools, glutamine/other carbon, lactate uptake, acidity |
| 2. Growth regulation | `GrowthControl` nutrient/pressure gates; cycling-quiescent cycle; `src/config/cell/biology.cpp`, `src/simulation/population/phenotype/phenotype.h` | No engine-level spheroid parameter fit yet; reduced WM983b spatial benchmark fit on normoxia only | Engine smoke tests pass; spatial benchmark fails frozen SD tolerance and held-out hypoxia | Fit engine spheroid; test pressure vs waste inhibition; measure phase profiles and reoxygenation |
| 3. Cellular adaptation | `HypoxiaResponse` memory; optional per-uptake `hypoxic_uptake_factor`; `src/simulation/cell/biology.h`, `src/simulation/population/transport.cpp`, `src/simulation/cell/metabolism.h` | WM793b single-memory recovery fit on day-2 reoxygenation, held-out day-4 switch (v2 observation rule); separate WM983b benchmark still frozen | Unit test confirms memory scaling of oxygen uptake; HCT116 switch test passes; WM793b held-out aggregate improves (19.8 vs 25.9 um training) but no readout meets frozen tolerance | Separate timescales/core clearance and endpoint-consistency repair tested on frozen switches and failed all readout tolerances; no extra state promoted; reopen only with fresh protocol separating rim/necrotic/hypoxic geometry and checkpoint-at-switch lifecycle validation |
| 4. Clonal evolution | `track_lineage`, founder/parent/generation, lineage CSV; `src/simulation/population/lifecycle.cpp`, `src/engine/run_output.cpp` | Neutral tracking only; no biological mutation/selection fit | Division/loss/ingestion/restart tests in coupled example | Add founder/descendant queries and event distinctions; compare neutral clone sizes to human barcoding only after validation |
| 5. Extracellular matrix | `FiberMatrix` + `ContactGuidance`; `src/config/tissue_biology.cpp`, `src/simulation/cell/biology.h`, `src/simulation/population/mechanics/mechanics.h` | No human invasion dataset fitted | Coupled example directional check | Get human oriented-collagen data; test rotation/sign symmetries; decide redraw vs per-step guidance; remodeling later |
| 6. Vascularization | `PerfusedVessels` + `VesselExchange`; `src/config/tissue_biology.cpp`, `src/simulation/field/diffusion.cpp` | No human vessel/flow dataset fitted | Exact washout balance in coupled example; 1-vs-4 GPU not yet run for this feature | Add radial oxygen/cylinder validation; record net transfer; fit measured flow geometry; pressure network later |

## Coupled verification

Use the [combined tests and eight spatial cases](../../../examples/metabolism/README.md#coupled-metabolism-checks)
and the [run record](real-simul-record.md#integrated-verification-on-phoenix-2026-12-19).
The membrane transport, lysis and medium controls now run alongside uptake,
product conversion and oxygen response. The tested concentration profiles
agree with the numerical reference. No single tested glucose parameter set
explains all three paper endpoints. Keep the membrane coefficients optional
and extend the coupled cases for subsequent mechanisms.

## Metabolism lever map

Detailed papers, calibration contracts, and acceptance criteria for each lever
are in [metabolism-goal.md](metabolism-goal.md). This table tracks what actually
exists and what evidence blocks or justifies promotion.

| Lever | Evidence status / primary papers | Python/experiment artifact | Fitted/validated result | Next action |
| --- | --- | --- | --- | --- |
| 0 Coupled established-process benchmark | `examples/metabolism/coupled_switch.py`, `coupled_switch_freeze.json`, `coupled_cells.csv`, `tests/test_coupled_switch.py` | Frozen before native run: one 20,000 um^3 voxel, two HCT116 cells, 0.5 mM glucose, 0.02->0.2 mM O2 switch at1.0 min,2 mM glutamine, saturable uptake + glycolysis + conversion + hypoxia memory; native H200 GPU run confirmed; membrane case adds opt-in glucose Eq. S8 exchange + intracellular pool + consumption-sourced lactate release; membrane_assay adds medium replacement and evaporation events | Reference and native GPU match within tolerance for full/no_conversion/no_glycolysis/no_memory/membrane/membrane_assay; 8 frames to2.0 min; budgets close including signed medium-event accounting; oxygen open boundary; low-O2 supply-limited0.4 fmol/step; glucose depleted at1.25 min; pairwise invariants and checkpoint-resume across1.0 switch exact; membrane pool/consumption/net-exchange, assay events and restart exact; tests5 passed (H200 GPU1; 1-vs-4 parity exact; FP64 coupled membrane/membrane_assay zero errors and medium events0.75) | Extend coupled case with next supported interaction; preserve default behavior and failed HCT116 low-supply transfer |
| 1a Glucose membrane transport + assay geometry | Mao 2018 (Methods + Fig. 2B, Table 1, S1 Eqs. S3-S9; PMID 30356233); Rousset 2022; Blondeel 2025 | `examples/metabolism/monolayer.py`, `examples/metabolism/membrane.py`, `examples/metabolism/mao_2018_layered.py`, `tests/test_membrane.py`; engine `MembraneExchange` (`Metabolism.membrane`, YAML `metabolism.membrane`), shared Kokkos membrane exchange/consumption kernel, snapshots/rules, `tests/test_metabolism.py`, `tests/test_validation.py`, `tests/test_coupled_switch.py` | Protocol recovered: 95k HCT116/0.2 mL, 8 starting concentrations (Fig. 2B), 5 µL serial samples at 1/2/4 h, 4 replicates; S1 40×164 µm layers = 6.56 mm depth, 5 µL/layer, 30.49 mm². Bulk-observable layered run reproduces 0.50/1.32 mM endpoints with published parameters (0.2226/0.7796 vs 0.22/0.80); direct fit Vmax 4.972, Km 0.0698. Held-out 0.10 mM still 0.0404/0.0426 vs digitized 0.0687 ± 0.0025 (~11 SD residual); top-layer reading over-predicts high endpoints. Opt-in Eq. S8 reversible exchange + intracellular pool implemented with backward-Euler coupled per-voxel solver; kinetic/limiting/mass-balance/export/division/ingestion/restart/rule tests pass; coupled membrane case matches frozen Python reference on H200; defaults unchanged. HCT116-specific kin/kout not promoted because low-supply failure persists | Obtain original replicate trajectories and sampling depth/mixing/evaporation metadata; test independent spheroid data before recommending HCT116 parameters |
| 1b Oxygen uptake + adaptation | Mao 2018 (Seahorse 6.35e-17 mol/cell/s, Km 1.33 uM assumed); Russell 2017; Murphy 2023 WM983b/WM793b/WM164 | `examples/tumor_biology/melanoma_benchmark.py`, `melanoma_adaptation.py`, `tests/test_melanoma_adaptation.py` | Normoxia->hypoxia held-out fails; WM793b single-memory reox fit generalizes aggregate (19.8 vs25.9 um) but fails structural tolerances; fresh WM164 switch calibration/training/held-out (63/40/28 spheroids; after fixing cell-line initial-condition scoping) gives recovery time0.55 d, aggregate60.80 training/67.44 held-out; held-out outer13.83 passes its tolerance but inhibited101.97, necrotic38.78, hypoxic78.10 fail; WM164 constant baseline normoxia49.01/hypoxia37.31 um (WM793 18.39/30.75); held-out day6 hypoxic bias-52.95 um(n6)/necrotic-22.06, day8 hypoxic-84.31/necrotic+20.67; pimonidazole 100 uM 3 h before fixation (current 3h readout); S1 segmentation uses manual polygon for blurred central FUCCI necrotic region and manual choice of pimonidazole boundary/std filtering (unknown segmentation uncertainty); separate tau_alpha candidate improves WM164 training57.70/held-out63.60 (hypoxic77.45, inhibited93.09, necrotic36.52, outer13.45) but hits tau_alpha≈instantaneous (0.12 d) and worsens WM793 held-out20.02 vs19.80; constant WM164 normoxia overpredicts necrosis day3/4 (+70.5/+80.6 um), underpredicts hypoxic day2 (-55.5) and inhibited sign flips; WM164 hypoxia overpredicts hypoxic day4/6 (+54.8/+58.4) and underpredicts inhibited day8 (-43.0); original Murphy model has separate necrotic-volume/core-clearance state; delayed core-radius candidate (tau_core fitted on constant+training only) improves WM164 training60.8→52.5/held-out67.44→60.65 (hypoxic78.1→60.68, inhibited101.97→86.88, necrotic38.78→57.33 worse, outer~14.1; tau_core0.79 d) and leaves WM793 held-out19.80 unchanged (training25.93→25.76); separating formation/clearance timescales collapses to tau_form≈tau_clear≈0.79 d (WM164)/0.214 d (WM793) with identical errors; Murphy S1 notes WM164 brightfield Movie S3 shows necrotic-core mass moving to periphery and exiting spheroid, wider WM164 prediction intervals due variability; calibrated brightfield tracking (`examples/tumor_biology/murphy_core_tracking.py`; Figure AA overlay errors 2.01/0.92 px outer/core radius,1.83/2.20 px centroids) across S1/S2/S3 at core-fraction0.05/outer0.80 finds S1 WM983b ts2.5 core radius55.9→11.7 px and offset1.15 outer radii at49.3 h (loss/exit-like;18 significant fragments), S2 ts5.5 single core max offset0.48 at66.6 h then regrows/recenters0.07, and S3 WM164 core72.4→133.4 px with near-loss/fragmentation at23.7 h and offset0.98 at25.6 h (full-frame threshold range0.73–0.99 across0.04–0.06) then recenter/regrowth; no movie scale bar, projection cannot identify out-of-plane 3-D mass/expulsion rate; still all tolerances fail, no extra state promoted; deox induction failure; fresh WM164 deoxygenation endpoint-consistency repair (`melanoma_core_fresh_switch.py`): legacy `critical=rc_n/sqrt(alpha(m))` gives aggregate192.86 um vs repaired `critical=rc_n+m*(rc_h-rc_n)` 76.28 um (tau1.054 d; outer36.78, inhibited109.72, necrotic76.48, hypoxic63.50), delayed core slightly worse76.45 um; all WM164 tolerances still fail, no engine state promoted | Residual audit: repaired WM164 deox outer bias +11.7 to +37.1, inhibited -68.1 to -121.2, necrotic -8.3 to +96.3, hypoxic +23.9 to +56.2 um; delayed core changes <1.2 um. Independent WM983 deox validation (fixed WM983 endpoints + WM164 repaired tau1.053584 d): legacy aggregate116.77 vs repaired40.62 um (outer21.71, inhibited51.27, necrotic46.02, hypoxic37.15) but all four WM983 tolerances still fail; no engine change promoted | Proceed to next unblocked metabolism lever/data-gap audit; reopen adaptation only with fresh protocol separating rim/necrotic/hypoxic geometry; keep repaired mapping/failures documented |
| 1c Lactate import/export + MCT | Grassian 2015/2016; Gaglio 2020; Saoub 2025; Tidwell 2022; Schmid 2016; Blondeel 2025; Barnes 2020 (`10.1038/s41416-020-0777-y`, PMC7188671, PMID 32152504) | `examples/metabolism/exchange.py`, `examples/metabolism/barnes_2020_hct116_rates.csv`, `examples/metabolism/lactate_benchmark.py`, `tests/test_metabolism.py`, `tests/test_lactate_benchmark.py` | Export yield implemented/calibrated from source fluxes; Barnes HCT116 untreated 24 h 5.6 mM Glc/2 mM Gln assay gives 506±30 Glc uptake and 996±58 lactate release fmol/cell/h (ratio 1.97, matching Gaglio 1.975; Grassian 21% 1.65 predicts 835 vs 996); frozen benchmark fits yield 1.650 on Grassian, predicts 834.8 held-out, residual -160.8 vs 2-SEM tolerance151.6 (z=-2.12) → held-out FAIL preserved; reserved Gaglio ratio predicts 999.4 (residual+3.8); 10 mM lactic acid pH 6.8 gives 410±45/1027±58 net release but 13C3-lactate enters pyruvate M+3/citrate M+2; no absolute lactate import flux; late Blondeel carbon balance fails | Extract absolute lactate uptake/oxidation flux with 13C mass balance or concentration series; test assay-condition-dependent yield/Pasteur mechanism before direction-aware/MCT import promotion. Jain original S1 access blocked; GPMM reanalysis Table S3 CO_HCT_116 processed one-column exchange (mmol/L/min, not independent replication) diagnostic comparison: lactate/glucose1.2849 vs frozen model1.6499 (abs err0.365) and stoich2.0 (0.715), glutamine/glucose0.2281 vs Gaglio0.4867 bounds outside, glutamate/glutamine0.0583 vs0.1639 bounds outside, glycine sign is uptake -0.0273/gln opposite release prediction; labels/units/sign convention core verified, no missing/censor, no replicate/assay metadata -> no pass/fail or engine promotion. Independent eLife Figure3S1B HCT116 72h ±serine ratios: +serine0.9283±0.2188 (n=3), -serine0.6350±0.0507; frozen model1.6499 fails 2SD tolerances both, model beats stoich2.0 in error but both fail; assay metadata complete: low-glucose DMEM base +25mM glucose/0.4mM glycine ±400uM serine,10% dialyzed FBS, no pyruvate,40k/6-well2mL72h,Y SI standard curves+cell-free blanks+AUC/volume normalization; common AUC/volume/time/blank factors cancel in ratio, so normalization cannot explain contraction; no refit/engine promotion |
| 1d Glutamine/amino acids | Gaglio 2020 (`10.1186/s40170-020-00227-4`, MOESM2 HCT116 control flux map); Hao 2016 (`10.1038/ncomms11971`, Fig. 7a HCT116 PIK3CA WT/mutant); Kandasamy 2021 (`10.1002/1878-0261.12999`, PMID34003553, HCT116 KRAS 3H-Gln); Umezaki 2026 (`10.1038/s41598-026-42753-z`, PMID41876618, HCT116 hypoxia/aspirin Gln); Frezza 2011 (`10.1371/journal.pone.0024411`, HCT116 hypoxia); DeBerardinis 2007; Hensley 2013; reductive carboxylation IDH1 2011 | `examples/metabolism/gaglio_2020_fluxes.csv`, `examples/metabolism/hao_2016_hct116_glutamine.csv`, `examples/metabolism/glutamine_evidence.csv`, `examples/metabolism/glutamine.py`, `tests/test_glutamine.py`; engine generic `conversions` (`Metabolism.conversions`, YAML `metabolism.conversions`, shared `product_release` kernel) | Gaglio relative ratios: GLN/Glc 0.4867, GLN->GLU 0.9769 of GLN uptake, GLU export 0.1639 of GLN, Lac/Glc 1.9752. Hao Fig. 7a (2 mM [U-13C5]Gln, 24 h, units nmol/h/10^6 cells = fmol/cell/h): WT ~76.8, PIK3CA-mutant (parental genotype) ~97.4. Generic conversion mechanism implemented and tested; defaults unchanged; no fitted HCT116 parameter promoted yet because Gaglio absolute units remain unstated and only one Hao concentration is available; glutamine literature pass closed under stopping rule (methods/supplement/deposited data checked, ratios retained, absolute flux units unresolved). GPMM Table S3 CO_HCT_116 processed reanalysis diagnostic: glutamine/glucose0.2281 vs Gaglio0.4867 (bounds outside), glutamate/glutamine0.0583 vs0.1639 (bounds outside), glycine net uptake-0.0273 per gln opposite release prediction; cross-assay/unreplicated column, no engine promotion. | Reopen only when a specific new measurement (concentration time course or confirmed absolute units) can change a pending modeling decision; otherwise query a different public primary dataset with assay metadata or proceed to next lever |
| 1e Fatty acids | Lin 2024 (`10.1016/j.aca.2024.342511`, PMID 38609261, HCT116 13C-palmitate NMR); Itzenhäuser 2026 (`10.1111/jcmm.71393`, HCT116 oleate); Giudetti 2026 (`10.1016/j.mcpro.2026.101554`, HCT116 PA/OA); Zaytseva 2015 (`10.18632/oncotarget.3783`, HCT116 FASN/FAO); Carracedo 2013 review | `examples/metabolism/fatty_acid_evidence.csv`, `examples/metabolism/fatty_acids.py`, `tests/test_fatty_acids.py` | Evidence matrix only: HCT116 takes up >90% of 100 µM BSA-palmitate over 24 h mostly into complex lipids with low β-oxidation (Lin 2024); oleate/palmitate induce lipid droplets/PLIN2 and alter survival (Itzenhäuser, Giudetti); FASN/etomoxir affect HCT116 OCR/FAO (Zaytseva). No absolute per-cell HCT116 uptake/oxidation flux with volume/cell count/time; no engine parameter promoted | Obtain cell-normalized medium fatty-acid depletion + β-oxidation/lipid fate time course and a second HCT116 condition before fitting or promoting fatty-acid kinetics |
| 2a Glycolysis/carbon/Pasteur | Grassian 2015/2016; Gaglio 2020; Saoub 2025; Tidwell 2022; Blondeel 2025 | `examples/metabolism/exchange.py`, `monolayer.py` | Yield depends on oxygen in example; late Blondeel 4-11 interval excess 9.75 mM remains failed | Freeze volume/evaporation and delayed-release tests; use paired pH/lactate/medium data |
| 2b Respiration/ATP | Russell 2017 Seahorse (`10.1038/s41598-017-15325-5`, PMID 29127321); Mao 2018 O2 (`10.1371/journal.pcbi.1006469`); Gaglio 2020 OCR/ATP (`10.1186/s40170-020-00227-4`, PMID 33005401); Frezza 2011 HCT116 hypoxia OCR (`10.1371/journal.pone.0024411`, PMID 21912692); Grassian 2015/2016; Barnes 2020; Alderweireldt 2026 HCT116 spheroid Seahorse/SXF media (`10.1038/s41598-026-43267-4`) | `examples/metabolism/respiration_evidence.csv`, `examples/metabolism/respiration.py`, `tests/test_respiration.py` | Evidence + stoichiometric bound: Mao O2 max = 228.6 fmol/cell/h; Barnes 506/995.6 glucose/lactate leaves 98.4% glucose carbon as lactate and only 49.2 O2 demand from residual glucose, a 179.4 fmol/cell/h O2 gap (78%); Grassian 21% residual glucose requires 317.4 > 228.6 O2; Frezza hypoxia increases glucose/lactate while partially preserving OCR; Russell ECAR is acidification not lactate-specific; Gaglio has OCR/ATP assays but no absolute per-cell ATP pool; Alderweireldt 2026 HCT116 spheroids (~48/well, Matrigel, XF DMEM pH7.4 ±10mM glucose/2mM Gln/1mM pyruvate; 2DG/etomoxir/BPTES/UK5099) gives relative OCR/ECAR and triglyceride/glycogen gene-expression responses but no absolute values or protein normalization; no ATP coupling parameter fitted/promoted | Measure HCT116 OCR + 13C-substrate oxidation + glucose/lactate exchange in the same assay and cellular ATP production/P/O before fitting respiration/ATP coupling |
| 2c Biosynthesis/growth demand | Gaglio 2020 HCT116 13C-MFA biomass reaction (`10.1186/s40170-020-00227-4`, PMID 33005401); Moscardó García 2021 biomass formulations (`10.1016/j.isci.2021.103110`, PMID 34622163); Mao 2018 HCT116 doubling (~19/22 h; `10.1371/journal.pcbi.1006469`); Shestov 2014 HCT116 glucose uptake ~100 fmol/cell/h (`10.7554/eLife.03342`, PMID 25009227); DeBerardinis/Hensley | `examples/metabolism/biomass_evidence.csv`, `examples/metabolism/biomass.py`, `tests/test_biomass.py`; `examples/tumor_biology/model.py` growth gate; melanoma benchmark | Gaglio HCT116 control biomass flux 0.00012153 (0–0.00075465), 15 components, no complex lipids/nucleotides, arbitrary units; point biomass fractions of measured uptake: GLN 2.3%, ARG32.0%, ASN13.0%, CYS42.6%, ILE100.1%, LEU30.2%, SER66.4% (wide intervals); Moscardó shows formulation sensitivity; Mao growth rate only; methods audited: Gaglio lacks absolute units/composition/nucleotides; Moscardo shows formulations sensitive but uses HeLa for BOFdat/no measured HCT116 composition; Mao gives doubling/cell volume but no dry mass/composition; Shestov total uptake includes maintenance and growth; targeted Europe PMC search found no primary measured HCT116 macromolecular composition/dry mass; absolute growth-coupled biomass demand remains data-blocked, no growth-coupled sink/rate promoted; cross-lever balance audit (`cross_lever_balance.py`) finds Barnes O2 gap179.4 fmol/cell/h requires fully oxidizing52% of Hao WT (41% mutant) or16% of Gaglio-scaled glutamine uptake, while Grassian21 residual glucose alone needs88.8 more O2 than Mao max; unresolved glutamine/FAO/lactate recycling/cross-study sinks named, no ATP/P/O assumed | Measure HCT116 macromolecular biomass composition and absolute biomass flux; separate maintenance from growth demand; freeze held-out growth condition before fitting/promoting biomass sink |
| 3a Storage/turnover | Blondeel 2025; Mao 2018; Lin 2014 HCT116 Bax-ko autophagy `1H/13C-MRS` (`10.1371/journal.pone.0092645`, PMID 24667972); Lee 2018 HCT116 xenograft lactate | `examples/metabolism/turnover_evidence.csv`, `examples/metabolism/turnover.py`, `tests/test_turnover.py`, `examples/metabolism/exchange.py` | Evidence only: Lin engineered/treated Bax-ko shows reduced intracellular lactate/excretion in autophagy (relative, reversible); Blondeel days4-11 late excess9.75 mM (15.60 gain vs5.85 glucose-only ceiling; ≥20.4% water loss alone); Lee static tumour lactate10.01 vs6.6 µmol/g; no untreated HCT116 pool time course or cell-free volume controls; no stored-carbon state promoted | Measure untreated HCT116 intracellular lactate/glycogen time courses with medium exchange, cell-free evaporation/volume controls and viable-cell integral before adding storage |
| 3b Death/lysis release | Mao 2018 anoxia survival/necrosis timing (`10.1371/journal.pcbi.1006469`); Lin 2014 Bax-ko necrosis/autophagy (`10.1371/journal.pone.0092645`); plan death/ingestion notes | `examples/metabolism/turnover_evidence.csv`, `examples/metabolism/turnover.py`, `tests/test_turnover.py`; engine internalized tracking tests; `MembraneExchange.lysis_release_fraction` + shared lysis-release kernel, snapshots/rules/lifecycle tests | Mao tags <0.15 µM O2 for24h +24h cytolysis delay and spheroid core necrosis day5 but measures no metabolite release; Lin Bax-ko necrosis 1.5-6.6% under starvation/PI-103; no paired medium metabolite+lysis data. Opt-in lysis release of membrane intracellular pool implemented with default fraction0 (unchanged behavior), next-exchange release of configured fraction, discard remainder/no repeat, snapshot `fraction_released_at_death`; opt-in ingestion transfer fraction implemented (default1) with snapshot reporting and ingestion tests; release also fires immediately before apoptotic/other removal when no lysis phase occurs; coupled lysis/reuse/refresh test (`tests/test_coupled_lysis.py`, 2 passed) verifies neighbor reuse across restart; no fitted HCT116 fractions | Collect paired HCT116 medium metabolite and viability/lysis-marker time courses (and cell-free lysis controls) before calibrating any death release parameter |
| 4 Acidity/pH/buffering | Swietach 2009 (`10.1074/jbc.M109.006478`, HCT116 spheroids); Hulikova 2011 (`10.1074/jbc.M111.219899`, HCT116 pHi/H+/HCO3−); Lee 2018 (`10.1038/s41416-018-0216-5`, HCT116 xenografts pHe/lactate); Barnes 2020 (`10.1038/s41416-020-0777-y`, pH 6.8 at 10 mM lactic acid; HCl/sodium-lactate controls); PMC2740455; Hulikova & Swietach 2026 review (`10.1002/bies.70101`) | `examples/metabolism/acidity_evidence.csv`, `examples/metabolism/acidity.py`, `tests/test_acidity.py`, `examples/metabolism/barnes_2020_hct116_rates.csv` | Evidence matrix: HCT116 spheroid core pHi≈6.3/pHe≈6.9 (EV), CA9 pHi≈6.6/pHe≈6.6; Hulikova pHi gradients 0.175–0.314 with mobile buffer ≈30 mM Hepes, cell radius 6.55±0.14 µm, H+ flux range 0.7–7.0 mM/min; Lee xenograft pHe 6.71 CA9 vs 6.86 EV, lactate 10.01 vs 6.6 µmol/g; Barnes pH 6.8 at 10 mM lactic acid. βcarb formula check 10.1 mM/pH; no paired time-resolved pH/lactate+medium buffer titration; no pH field/acid load promoted | Obtain HCT116 paired medium pH/lactate time course with known bicarbonate/HEPES composition and acid/HCl titration before fitting acid load/buffer capacity |
| 5 Regulation/adaptation | Murphy 2023; our WM793b/WM983b manifests | `examples/tumor_biology/melanoma_adaptation.py`; engine `hypoxia_memory` | `hypoxic_uptake_factor` in engine; single-memory structural prediction incomplete; extra timescales not justified | Fresh WM164/WM983 switches and core-clearance/mechanics/endpoint repair all fail frozen tolerances; no extra state promoted; next reopen only with new geometry-separating protocol or checkpoint-at-switch engine validation if a mechanism is accepted |
| 6 Observation/assay models | Mao 2018; Rousset 2022 (`10.1038/s41378-021-00348-w`, PMID 35136653); Blondeel 2025 (`10.1038/s41596-025-01150-y`); Murphy 2023 (`10.1371/journal.pcbi.1010833`, PMID 36634128) | `examples/metabolism/observation_evidence.csv`, `observation.py`, `tests/test_observation.py`, `examples/metabolism/spheroid.py`, `mao_2018_layered.py`, melanoma benchmark/adaptation scripts, `examples/metabolism/assay_volume.py`, engine `medium_schedule` (`MediumChange`, shared Kokkos replace/evaporate kernels, checkpoint cursor), `tests/test_metabolism.py`, `tests/test_validation.py`, coupled `membrane_assay` | Audit records resolved inputs (Mao 6.56 mm depth/30.49 mm²/5 µL sampling; Rousset diameter/boundary/drop-volume/sensor assumptions; Blondeel schedule/late balance + protocol 200 µL/well working volume, sealing membrane, 100 µL partial-refresh residual → 585/3120/1170/1950 nmol days4-11; Murphy 5000 cells/200 µL/days3,7 replacement/frozen readouts) and missing inputs (Mao replicates/mixing/evaporation; Rousset raw traces/drop shape; Blondeel whether Fig3b used exact200 µL plus measured evaporation/cell-free controls/viable integral; Murphy replicate radial sections/segmentation; snapshot readout utility added in `examples/tumor_biology/spheroid_readout.py` + `tests/test_spheroid_readout.py` (outer convex-hull cell-disk radius, inhibited 20% live cycling crossing, necrotic death-model101 radius, hypoxic 1.32% field crossing; explicit slab/phase/death/oxygen assumptions, smoke 1-cell outer8.41um; not validated against confocal sections); observation sensitivity (`section_observation_sensitivity.py`): existing engine snapshots are 2-D z=0 n<=4 so slab vs projection difference0; synthetic 3-D WM983b normoxia day8 geometry shows full projection breaks inhibited readout (0 vs ~174 um), centered 5-40um slabs shift outer<=4.9/inhibited<=3.1/necrotic0 um and cannot explain residuals (outer+13.3,inhibited-27.6,necrotic+29.0), only extreme1um or80um-offset sections can match outer residual; sensitivity-only, no retuning; O2 conversion0.18-0.22 mM shifts hypoxic radius170.3-176.6 um (~±3 um); held-out WM983b hypoxia day6 residuals outer-59.3/inhibited-174.1/necrotic+2.9/hypoxic-24.8 um, section-selection range outer18.1/inhibited0/necrotic22.0 um; only extreme section shift can touch necrotic +2.9, outer/inhibited cannot be explained; area-equivalent vs max-extent necrotic readout changes day8 residual+28.5 to+23.1 um at10um slab (still fail tolerance) and heldout+3.1 to+0.2; outer area-equivalent304.94 vs max-extent310.92 at10um (saved prediction311.00) changes day8 outer residual13.35->7.29 (inside9.32 tolerance) but not inhibited/necrotic or heldout outer-59.3; homogeneous simpler baseline outer305.76 with zero internal radii; Blondeel avg18.6 nmol/h/spheroid days4-11 vs Schmid2.21 nmol/h/480um spheroid (8.4x; size/cell normalization needed); opt-in well-mixed assay `medium_schedule` implemented with replace/evaporate formulas, validation, shared Kokkos kernels, snapshot/checkpoint cursor and coupled membrane_assay comparison; sampling-only remains bookkeeping no-op; no fitted protocol/volume or biological mechanism promoted | Park section uncertainty with reopening condition: measured confocal section thickness/center and segmentation uncertainty; no retuning on used held-out data. Next: next ready evidence/observation test |

## 1. Cellular metabolism (HCT116)

**Mechanism and state.** Living cells request saturable Michaelis-Menten uptake
`max_rate * C / (half_saturation + C)` in fmol/cell/min; competing cells in a
voxel share supply proportionally; optional `Glycolysis` releases lactate from
realized glucose uptake. Realized rates populate rules and snapshots. New state is
none beyond existing `metabolic_fluxes` and optional internalized amounts; the
normal lifecycle/restart tests cover initialization, division, death, insertion,
ingestion and slot moves. Typed Python: `Metabolism`, `MichaelisMenten`,
`Glycolysis` in `python/physicell/biology.py`. YAML: `docs/settings-reference.md`.

**Evidence and scope.** Human HCT116 cultures: Mao et al. 2018 (DOI
`10.1371/journal.pcbi.1006469`, Fig. 2B and Table 1) for glucose/oxygen kinetics;
Grassian et al. Tables S1/S3 for glucose/lactate fluxes; Tidwell et al. Fig. 6
for 2D/spheroid lactate yield; Blondeel et al. 2025 Fig. 3b for 11-day spheroid
glucose/lactate; Rousset et al. 2022 for spheroid transport. Assay geometry,
medium, cell count and sampling differ between studies and remain explicit in
`examples/metabolism/README.md` and `docs/plans/tumor-biology/metabolism-evidence.md`.

**Calibration contract.** Monolayer/multilayer values come from the source
studies, not a new fit here. The committed 11-day forecast is a frozen failure,
not a refitted forecast; no new HCT116 tolerance was frozen before this audit.
Native output is compared to the standalone integrated equation separately from
the experimental comparison.

| Input | Value | Provenance |
| --- | ---: | --- |
| Glucose max (multilayer) | 4.272 fmol/cell/min | Estimated from Mao multilayer transport |
| Glucose max (monolayer) | 5.4 fmol/cell/min | Fitted to Mao monolayer depletion |
| Glucose half-saturation | 0.092 mM | Fitted in Mao monolayer culture |
| Oxygen max | 3.81 fmol/cell/min | Measured in Mao monolayer culture |
| Oxygen half-saturation | 0.00133 mM | Assumed in Mao et al. |
| Normoxia lactate yield | 1.650 mol/mol | Grassian 21% O2 flux ratio |
| Hypoxia lactate yield | 1.882 mol/mol | Grassian 2% O2 flux ratio |
| 2D spheroid yield check | 0.258 mol/mol | Tidwell 4-day monolayer data |
| Hypoxia uptake factor | 2.49 | Grassian 2% / 21% glucose flux ratio |
| Normoxia reference rates | 302.2 glucose / 498.6 lactate fmol/cell/h | Grassian tracer medium 17.5 mM glucose |
| Hypoxia reference rates | 752.4 glucose / 1416.0 lactate fmol/cell/h | Grassian 2% O2 |

**Validation.** On H200 GPU1, native/standalone agreement is within `1.3e-4 mM`
over 11 days and `1e-5` relative tolerance on reference rates. Agreement with
experiment is poor: day-11 forecast glucose is ~0 vs observed 13.85 mM and lactate
is 8.64 vs 20.13 mM. Days 4-11 at fixed volume allow at most 5.85 mM lactate from
concurrent glucose loss while 15.60 mM appeared (9.75 mM excess). Water loss alone
needs at least 20.4% at yield 2 (62.6% at the Tidwell yield); delayed release
could hide up to 14.725 mM from the early interval. These candidate causes are not
distinguished by the endpoints.

**Omissions and next questions.** The membrane prototype
(`examples/metabolism/membrane.py`) evaluates Mao S1 Eq. S8
`U=(kin*C_ex-kout*C_in)*V^(2/3)` and adds a 1.2 pL intracellular compartment
with `Km=0.092 mM` fixed. Fitting the 0.50/1.32 mM four-hour points gives
`max=5.332 fmol/cell/min`, equivalent symmetric conductance `7.849/min`, and
predicts 0.0403 mM at the excluded 0.10 mM condition versus ~0.07 mM observed
(direct curve: 0.00037 mM). Membrane resistance helps but does not resolve the
mismatch, so HCT116 parameters are withheld while the opt-in Eq. S8 mechanism is
implemented in the engine (`Metabolism.membrane`, snapshots, rules, lifecycle
tests, coupled membrane benchmark); optional lysis release of the membrane pool
is implemented with default fraction0. Explicit energy/ATP, stored carbon,
glutamine or other substrate membranes, lactate uptake, medium volume/sampling
and pH remain absent as calibrated mechanisms. Next evidence:
original replicate trajectories and well geometry/volume, cell-free controls,
frequent sampling with medium exchange, intracellular lactate, and parallel
`13C`-glucose/`13C`-glutamine tracing. Keep HCT116 rates scoped to HCT116 until
another cell line is measured.

## 2. Growth regulation and WM983b spheroid benchmark

**Mechanism and state.** Engine: `GrowthControl` multiplies the single stochastic
exit rate of the first live phase by nutrient and/or pressure gates; arrest is
reversible through the existing cycle; no extra `is_arrested` state. Lifecycle is
the existing cycle state. Standalone benchmark: reduced spherical Greenspan
radius model with quasi-steady oxygen diffusion/consumption (`Rc`) and a separate
waste-inhibited radius (`Rd`) fitted on normoxia. The engine spheroid model and
its readout pipeline are not built yet.

**Evidence and scope.** Human metastatic melanoma WM983b, FUCCI-transduced;
Murphy et al. PLoS Comput Biol 2023, DOI `10.1371/journal.pcbi.1010833`, data at
github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation commit
`4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4`. Assay: 5000 cells/well in 96-well
agarose-coated plates, Tu4% medium 200 uL/well, 50% medium replaced days 3 and 7,
endpoint equatorial confocal sections days 2/3/4/6/8, normoxia 21% O2, hypoxia 2%
O2. Readouts: outer, inhibited (20% cycling boundary), necrotic, hypoxic
(pimonidazole threshold 1.32% O2).

**Calibration contract (frozen in `output/tumor-biology/melanoma/freeze.json`).**
Calibration = WM983 normoxia (57 spheroids); held out = WM983 hypoxia (28);
reserved adaptation = WM983 deoxygenation (54) plus WM793/WM164 reoxygenation
day-2/day-4 scenarios (67/46, 47/43). Each non-missing spheroid has equal weight
within a readout and each readout equal aggregate weight; zeros include measured
absence. Acceptable errors = calibration median within-day biological SD
(outer 9.32, inhibited 19.92, necrotic 14.36, hypoxic 14.35 um). Initial radius
is the measured day-2 mean per condition (normoxia 214.53 um, hypoxia 178.03 um).
Simpler baseline = homogeneous exponential outer growth with inner readouts 0.
Transfer assumption: fixed oxygen consumption/waste, hypoxia `Rc` scales
`sqrt(2/21)`, `Rd`, `s`, `lambda` fixed.

| Parameter | Fit (normoxia) | Provenance / note |
| --- | ---: | --- |
| Proliferation volume rate `s` | 0.21139 /day | Fitted here on WM983 normoxia |
| Necrotic loss `lambda` | 0.08317 /day | Fitted here on WM983 normoxia |
| Oxygen critical radius `Rc` | 233.37 um | Fitted here; encodes uptake/diffusivity |
| Waste radius `Rd` | 226.64 um | Fitted here; waste threshold/diffusivity product |
| Homogeneous `s_h` | 0.17716 /day | Simpler baseline fit to outer radius |
| Transferred hypoxia `Rc_h` | 72.02 um | Predicted from `sqrt(2/21) Rc` |

**Validation.** Standalone Python benchmark on CPU (capability checks on H200
GPU1). Calibration spatial RMSE (um): outer 13.19, inhibited 34.62, necrotic
29.03, hypoxic 25.24; all above frozen SD tolerances. Held-out hypoxia spatial
RMSE: outer 40.03, inhibited 149.87, necrotic 59.57, hypoxic 25.32 (bootstrap 95%
CI in `results.json`). Homogeneous held-out aggregate is worse (128.7 vs 84.0 um).
Mechanistically, fixed normoxia oxygen consumption predicts 132 um necrosis at
hypoxia day 2 vs observed 0 and no inhibited region (`Rd > Rc_h`); avoiding that
requires roughly `alpha_h/alpha_n <= 0.164` in this geometry. The frozen model
therefore fails; do not hide this by refitting on held-out hypoxia.

**Omissions and next questions.** No engine agent-based WM983b spheroid or
equatorial-section readout yet; oxygen-only vs waste vs pressure inhibition of
division is unresolved; no cell size/mechanics, glucose/glutamine, pH, contact
inhibition, cell-line transfer (WM793b/WM164), or reoxygenation mechanics. Next
experiment: implement/fit adaptive oxygen uptake on one reserved switch and
predict another; then build the engine readout and test pressure/waste gates.

## 3. Cellular adaptation and hypoxic uptake

**Mechanism and state.** One scalar `hypoxia_memory` per cell integrates low
oxygen toward 1 with `induction_time` and recovers toward 0 with `recovery_time`
using exact exponential updates each transport interval. New:
per-uptake positive `hypoxic_uptake_factor` (default 1) scales `max_rate` linearly
with memory toward `max_rate * hypoxic_uptake_factor` for any substrate, reusing
`michaelis_menten::demand`. Initialization comes from type `initial`; same-type
division copies memory; relocation preserves; type change resets; dead cells stop
updating; checkpoint/snapshot expose the existing column; no new state or
checkpoint field. YAML validation requires `phenotype.adaptation` and rejects
duplicate specification with `glycolysis.hypoxic_uptake_factor`.

**Evidence and scope.** HCT116 adaptation values in `examples/metabolism` are
illustrative (threshold 0.05 mM, 60 min induction/recovery), not fitted. WM983
held-out hypoxia failure motivates oxygen-uptake adaptation; Murphy et al.
estimated deoxygenation adaptation timescales (e.g. `tau_alpha = 0.23 days`) and
distinct normoxic/hypoxic oxygen consumption. No response-time parameter has been
fitted in this work yet; reserved switches are untouched.

**Calibration contract (WM793b switch test, separate from WM983b).** Frozen in
`output/tumor-biology/melanoma-adaptation/freeze.json` using the published WM793b
workbook. Constant normoxia + hypoxia (93 spheroids) calibrate the two endpoint
parameter sets; post-switch day-2 reoxygenation rows (55 spheroids, days 3,4,6,8)
fit one recovery time; post-switch day-4 reoxygenation rows (23 spheroids, days
6,8) are held out. Tolerances are median within-(condition,day) biological SD
from the constant WM793b data: outer 10.88, inhibited 16.85, necrotic 8.27,
hypoxic 21.10 um. The model has one scalar memory `m(t)=exp(-(t-ts)/tau)`:
`s`, `lambda`, `Rd` interpolate linearly between hypoxic and normoxic endpoints;
oxygen consumption ratio derives from the endpoint critical radii
(`alpha_h/alpha_n = (2/21)(Rc_n/Rc_h)^2`) and `Rc` is recomputed from `p_inf`
and `alpha(m)`. The new uptake factor defaults to 1, so existing models and
checkpoints are unchanged.

**Validation.** Typed round-trip/conflict tests, invalid YAML tests, missing
adaptation rejection, and GPU1 test where memory=1 gives oxygen uptake
`0.25 * 3.81 * 0.2 / (0.00133 + 0.2)` fmol/cell/min and expected memory decay:
`22 passed in 5.77 s` after incremental CUDA rebuild (CLI 4 s, Python 3 s).
Existing HCT116 switch/restart test still passes. This verifies implementation,
not biological validity. The WM793b standalone switch test (CPU) was audited for
local minima with deterministic multi-start fits. The v2 observation rule masks
`hypoxic` only where `PIMOuterRadius < NecroticRadius`, following Murphy et al.
Fig BB(c) which excludes images where pimonidazole does not surround the core
(53 rows overall; WM793b hypoxia 7, training switch 1, held-out switch 2); v1
results are preserved in `results-v1.json`. Endpoint fits: normoxia
`s=0.2518/day`, `lambda=4.69/day`, `Rc=269.1 um`, `Rd=243.1 um`; hypoxia
`s=0.0548/day`, `lambda=0.375/day`, `Rc=302.0 um`, `Rd=157.1 um` (the model
still trades away ~51 um necrotic RMSE for the hypoxic/hypoxic-radius fit);
`alpha_h/alpha_n=0.0756`, fitted recovery time `tau=1.98 days`. Training day-2
switch RMSE (um): outer 16.61, inhibited 44.92, necrotic 11.63, hypoxic 16.16
(aggregate 25.93). Held-out day-4 switch RMSE: outer 12.05, inhibited 32.66,
necrotic 10.96, hypoxic 15.36 (aggregate 19.80). Frozen tolerances (outer 10.88,
inhibited 16.85, necrotic 8.27, hypoxic 10.50 um) are not met on any readout.
The held-out aggregate improves over training, so one timescale broadly
transfers between switch days, but one memory variable does not reproduce
proliferation/rim or core structure within experimental variability.

**Omissions and next questions.** The WM793b hypoxia constant fit predicts no
necrotic core while observed necrosis reaches ~67 um by day 6, and the model
lacks a separate necrotic-core clearance/recovery mechanism; plan adaptation
requires checking mechanics and clearance before attributing core displacement
to memory. A model-comparison run added separate timescales (oxygen/waste vs
growth/death: train aggregate 22.98, held-out 23.67 um; four independent
timescales: train 21.43, held-out 23.97 um) versus the single-memory baseline
(train 25.93, held-out 19.80 um). Extra timescales improve training fit but
worsen held-out aggregate (mostly outer radius), so they do not justify added
state. A fresh untouched WM793b deoxygenation prediction using the frozen
recovery time as an induction time fails strongly: aggregate RMSE 103.99 um,
predicted outer collapses to 116 um at day 3 (observed 198.7) with zero
inhibited radius and missing recovery; induction and recovery cannot share one
timescale. Refitting a separate induction time on that deoxygenation development
protocol drives `tau_ind` to the 0.0132 day lower bound and lowers aggregate
RMSE to 65.08 um, but the constant-hypoxia endpoint still predicts zero necrosis
while deoxygenation observes ~92 um at day 3 and predicts no delayed core;
inhibited/hypoxic radii stay underpredicted. A dynamic necrotic-core
formation/clearance candidate was also tested: because the constant-hypoxia fit
still selects `Rc > Ro` (zero equilibrium core) to match the hypoxic-radius
readout, lower-Rc basins worsen hypoxic radius and give no improvement
(best dynamic loss 945 vs frozen 30.75 um aggregate at the same high-Rc
solution); no core-dynamics engine change is justified yet. Next: separate core
clearance and proliferation/rim timescales, repair the constant-hypoxia endpoint
fit, and validate on a fresh switch/cell line. Checkpoint boundary-schedule
cursor remains unpersisted; other substrates and hypoxia intensity/duration
effects need literature and data.

## 4-6. Features awaiting quantitative calibration

- **Clonal evolution:** neutral lineage tracking works (founder/parent/generation,
  division/loss/ingestion, restart); no human dataset fitted. Add query helpers,
  death-onset/type-change events, and test tracking-on vs tracking-off identical
  biological state before comparing to human colorectal barcoding.
- **Extracellular matrix:** static fiber axes guide motility at redraw; no human
  oriented-collagen calibration. Need rotation/sign-symmetry tests, boundary and
  step-cadence checks, and human invasion data before density/remodeling.
- **Vascularization:** prescribed vessel segments exchange bidirectionally before
  uptake; exact washout balance only. Need radial cylinder/analytical validation,
  net-transfer output, measured human vessel geometry/flow, then pressure network.
