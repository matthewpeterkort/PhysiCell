# Goal: oxygen adaptation in human melanoma spheroids

## Objective

Determine the smallest cell-local adaptation model that predicts untreated human
melanoma spheroid responses to constant oxygen and oxygen switches, then
implement and validate it in PhysiCell without silently transferring parameters
across cell lines or fitting on held-out data.

Current evidence: constant-normoxia WM983b parameters fail held-out constant
hypoxia (immediate predicted necrosis at day 2). A single WM793b memory time
constant fitted on day-2 reoxygenation transfers to day-4 reoxygenation at
similar aggregate error, and passes held-out hypoxic radius tolerance, but fails
outer, inhibited and necrotic radii. A fresh separately labeled WM164 benchmark
(63 constant spheroids, 40 training-switch, 28 held-out day-4-switch) after
fixing cell-line scoping of initial outer radii gives recovery time 0.55 d and
aggregate 60.80 um training / 67.44 um held-out; held-out outer13.83 um passes
tolerance, but inhibited101.97, necrotic38.78 and hypoxic78.10 fail. Diagnostics
show WM164 constant-endpoint baseline error is still large (normoxia aggregate
49.01 um, hypoxia 37.31 um; WM793 normoxia 18.39, hypoxia 30.75) and the day-4
held-out switch underpredicts day-6 hypoxic radius by 52.95 um (n=6 masked) and
necrotic by 22.06 um, then day8 hypoxic by84.31 and overpredicts necrotic by
20.67 um. The protocol adds 100 uM pimonidazole for 3 h before fixation at each
endpoint, so the hypoxic readout reflects current hypoxia rather than long
adduct history. A separate oxygen-consumption timescale (tau_alpha) fitted only
on day-2 training improves all WM164 metrics (training57.70/held-out63.60;
hypoxic77.45, inhibited93.09, necrotic36.52, outer13.45) but worsens WM793
held-out19.80 -> 20.02; all tolerances still fail and tau_alpha hits 0.12 d.
The fitted tau_alpha (0.12 d) is effectively instantaneous alpha recovery; using
tau_alpha near zero collapses to the same result, so it does not identify a slow
oxygen-consumption timescale. Corrected constant WM164 diagnostics show normoxia
overpredicts necrotic radius at day3/4 by 70.5/80.6 um and underpredicts hypoxic
radius day2 by 55.5 um with inhibited sign flips; hypoxia overpredicts hypoxic
radius day4/6 by 54.8/58.4 um and underpredicts inhibited radius day8 by 43.0 um.
The original Murphy reoxygenation model carries a separate necrotic-volume state
with core clearance/infilling terms (lambdatilde, nu, tau_lambdatilde) rather
than instantaneously tying necrotic radius to outer/critical radius. A minimal one-parameter delayed necrotic-core radius candidate (tau_core fitted
on constant normoxia/hypoxia plus day-2 training; day-4 held out) improves WM164
training aggregate 60.80 -> 52.50 um and held-out 67.44 -> 60.65 um (held-out
hypoxic 78.10 -> 60.68, inhibited 101.97 -> 86.88, but necrotic worsens 38.78 ->
57.33; outer 14.10; tau_core 0.79 d). WM793 held-out stays 19.80 um (training
25.93 -> 25.76; tau_core 0.21 d). Separating formation and clearance timescales
collapses to tau_form≈tau_clear≈0.79 d in WM164 (0.214 d WM793) with identical
errors, so one relaxation time fits the data no better than two. All frozen
tolerances still fail; this is motivating evidence for core dynamics but not yet
sufficient to promote a state. The next issue is necrotic-readout bias/segmentation
(the candidate worsens WM164 necrotic RMSE 38.78→57.33) while preserving frozen
failures. S1 image-processing details show manual review, polygon drawing for
blurred central FUCCI necrotic regions, and manual selection of the pimonidazole
hypoxic boundary with/without standard-deviation filtering; segmentation
uncertainty is unquantified and may contribute to structural residuals. S1 also
notes WM164 brightfield time-lapse Movie S3 shows necrotic-core mass moving to
the periphery and exiting the spheroid, with wider WM164 prediction intervals due
to greater variability; a core-radius relaxation alone cannot model this
expulsion/mechanics. S1, S2, and S3 movies were downloaded locally (S1/S3:
1280x944, 74 frames, 2 fps, 72 h; S2: 1280x944, 170 frames, 4 fps, 168 h) and
tracked with `examples/tumor_biology/murphy_core_tracking.py`, calibrated on
Figure AA published red/cyan overlays (mean abs errors 2.01 px outer radius,
0.92 px core radius, 1.83 px outer centroid, 2.20 px core centroid). At
core-fraction 0.05 and outer-fraction 0.80: S1 WM983b ts2.5 core radius
55.9→11.7 px with centroid offset reaching 1.15 outer radii at 49.3 h
(loss/exit-like; 18 significant fragments); S2 ts5.5 remains one core (max
offset 0.48 outer radii at 66.6 h) and regrows/recenters to 0.07, matching no
single-object exit; S3 WM164 ts2.5 core radius 72.4→133.4 px, nearly
vanishes/fragments near 23.7 h (min 6.4 px, 7 fragments), max offset 0.98
outer radii at 25.6 h (full-frame threshold sensitivity 0.73–0.99 across core
fractions 0.04–0.06), then recenters/regrows by 72 h. Brightfield movies lack scale bars
and projection tracking cannot measure out-of-plane 3-D mass; the qualitative
non-radial motion/expulsion exists but does not identify a unique volume/rate
law, so no engine state was promoted. Failed predictions remain visible.

Fresh-switch endpoint-consistency repair (WM164): the legacy critical-radius
mapping `critical=rc_n/sqrt(alpha(m))` fails to reach the fitted hypoxic
endpoint at m=1 (835 um vs fitted 258 um). `examples/tumor_biology/melanoma_core_fresh_switch.py`
repairs the mapping to `critical=rc_n+m*(rc_h-rc_n)` and tests it without
using deoxygenation for fitting. Using constant endpoints plus day-2
reoxygenation training only, refit tau changed from 0.411 d (legacy) to 1.054 d
(repaired). On the previously untouched WM164 deoxygenation switch (37 rows,
days 3/4/6/8), legacy aggregate RMSE is 192.86 um (outer 68.93, inhibited
240.79, necrotic 145.06, hypoxic 254.96); repaired is 76.28 um (outer 36.78,
inhibited 109.72, necrotic 76.48, hypoxic 63.50). Adding the delayed core state
on the repaired mapping (tau_core 0.019 d) gives aggregate 76.45 um, slightly
worse; all readouts still fail frozen WM164 tolerances (outer 17.38, inhibited
30.96, necrotic 25.16, hypoxic 20.19 um). The endpoint-consistency repair helps
this fresh switch, but delayed core is not supported; no engine state is
promoted. Next concrete action: audit the remaining repaired fresh-switch
residual/hypoxic-readout bias and freeze a repaired-mapping validation contract
before any engine change.


Fresh-switch residual audit and repaired-mapping validation contract: on the
repaired WM164 deoxygenation predictions, outer bias stays positive (+34.8,
+37.1, +11.7, +24.9 um on days 3/4/6/8), inhibited radius is underpredicted
throughout (-110.2, -121.2, -68.1, -88.5 um), necrotic radius crosses from
-8.3 um at day 3 to +85.8/+96.3 um at days 6/8, and hypoxic radius is
overpredicted (+23.9, +42.3, +56.2, +32.5 um). Delayed core changes these by
<1.2 um. Legacy mapping predicts zero inhibited and hypoxic radius after the
switch, explaining most of its 192.86 um error. Next validation contract is
frozen before further fitting: on WM983, fit constant normoxia and hypoxia
endpoints once from their constant rows with the frozen objective, fix recovery
time to the WM164 repaired day-2 training value 1.053584 d (WM983 has no
post-day-2 reoxygenation training rows), compute alpha ratio from the WM983
endpoint critical radii, compare repaired endpoint-consistent mapping against
the legacy simpler baseline using the existing readouts, equal readout weights,
and frozen WM983 benchmark tolerances, and score the remaining untouched reserved
adaptation condition (WM983 deoxygenation, days 3/4/6/8) once without refitting
or day/readout-specific retuning. No engine change is promoted unless this independent validation is
reported with all pass/fail readouts; failed forecasts remain preserved.


Independent WM983 deoxygenation validation (frozen contract): with WM983
constant endpoint fits and fixed WM164 repaired tau=1.053584 d, the legacy
mapping gives aggregate RMSE 116.77 um (outer 38.95, inhibited 148.56, necrotic
81.36, hypoxic 155.99); repaired mapping gives 40.62 um (outer 21.71, inhibited
51.27, necrotic 46.02, hypoxic 37.15). The repair reduces error on both fresh
switches, but all four set readouts still fail frozen WM983 benchmark tolerances
(outer 9.32, inhibited 19.92, necrotic 14.36, hypoxic 14.35 um). Repaired
per-day biases are outer +14.6/+20.4/+20.7/+20.3, inhibited
-47.3/-25.4/-22.7/-45.7, necrotic -3.3/+32.8/+54.7/+34.4, hypoxic
+25.9/+39.3/+42.6/+31.7 um on days 3/4/6/8; delayed core was not scored on
WM983 because tau_core was not trained in that line. No engine change is
promoted: endpoint-consistency repair is a supported diagnostic improvement but
structural readout/shape errors remain. Next concrete action: stop extending
this model family for now and proceed to the next unblocked metabolism lever or
data-gap audit, keeping the repaired mapping and failed validation documented;
reopen only with a fresh protocol that separates rim/necrotic/hypoxic geometry.


## Success criteria

1. **Frozen benchmark integrity.** Every fit uses a frozen manifest with assay,
   split, readout definitions, replicate weights, tolerances and simpler
   baseline preserved. If a held-out condition informs model selection, relabel
   it development data and evaluate on a fresh untouched switch or condition.
2. **Global baseline fits.** Constant normoxia and hypoxia parameter fits are
   checked against multiple starts or an independent optimizer so conclusions
   are not artifacts of a local minimum; report calibration and held-out error
   with biological-replicate uncertainty separately.
3. **Minimum mechanism.** Compare one memory variable, separate timescales for
   oxygen uptake/proliferation/core clearance, and a mechanics/clearance control.
   Add a new state variable or mechanistic term only when a simpler variant
   fails a measured switch recovery curve, and state what measurement separates
   the alternatives.
4. **Engine fidelity.** Any accepted mechanism uses typed Python config, existing
   YAML validation and shared Kokkos kernels. Specify initialization,
   inheritance, reset, relocation, death, output and restart behavior. Verify
   exact pulse/recovery curves, identical final oxygen with different histories,
   zero-length pulses, checkpoint at a switch, interval refinement, native vs
   standalone agreement and preserved defaults.
5. **Hardware and reviewability.** Run targeted single-H200 tests on the same
   build artifacts, then independent multi-GPU trials and a separate 1-vs-4 GPU
   partition/scaling case with separate configs, seeds, logs and run directories.
   Update `feature-map.md` and `real-simul-record.md` with what matched, what
   failed, what ran on hardware and what remains unresolved.

## Slices

1. **Baseline audit.** Improve deterministic multi-start fitting and recheck the
   frozen WM983b normoxia/hypoxia and WM793b constant endpoint fits. Preserve
   the existing frozen manifests and failed held-out forecasts.
2. **Adaptation model selection.** On WM793b, fit candidate laws (single memory,
   separate timescales, core clearance/recovery) to day-2 reoxygenation. Treat
   day-4 reoxygenation as development once it guides selection; score a fresh
   untouched protocol (WM793b deoxygenation and/or separately labeled WM164
   reoxygenation transfer) and report proliferation/rim/necrotic recovery
   separately. The WM164 frozen benchmark now gives 60.7/69.8 um training/held-out
   aggregate with all readouts failing; use it as frozen evidence before changing
   state or mechanics. Check whether core motion requires mechanics or clearance
   first.
3. **Engine implementation.** Promote only the justified adaptation parameters
   or state into typed config/YAML and shared kernels, with lifecycle and restart
   compatibility tests and native-vs-standalone comparison.
4. **H200 validation and record.** Run single-GPU smoke/regression, four
   independent trials and the 1-vs-4 GPU case; update the feature map with
   accepted and deferred mechanisms and the next literature questions.
