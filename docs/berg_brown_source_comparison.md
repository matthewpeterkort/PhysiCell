# Berg and Brown (1972) — source-backed comparison

Primary source: Berg HC, Brown DA. "Chemotaxis in *Escherichia coli*
analysed by Three-dimensional Tracking." *Nature* 239(5374):500–504,
27 October 1972. DOI 10.1038/239500a0. Local scan:
`/sandbox/.openclaw/research/berg-brown-1972.pdf` (5 pages, 483,922 bytes,
scanned-image PDF, no text layer); OCR companion:
`/sandbox/.openclaw/research/berg-brown-1972.ocr.txt` (583 lines).
Public mirror: https://nvladimus.github.io/pdf/1972Berg-Brown.pdf.

Evidence status: values below are taken from the OCR companion and
cross-checked for internal consistency (Table 3 against Fig. 5 text,
Table 2 concentrations against the Table 2 footnote, Table 1 against the
page-1 text). The OCR's table layout is column-scrambled; where a value
could not be verified, it is flagged. The four Table 2 mean run lengths
were dropped by the OCR and are **not recovered** (see §4). No value in
this document is invented.

## 1. Direct measurements

### 1.1 Table 1 — run-twiddle analysis in homogeneous, isotropic medium

Wild type AW405 (35 bacteria, 20 min total tracking), unc602
(uncoordinated, 10 bacteria, 3.0 min), cheC497 (nonchemotactic,
14 bacteria, 2.7 min). Means ± one standard deviation; each twiddle or
run weighted equally; mean speed weighted equally per bacterium.

| Quantity | AW405 (wild type) | unc602 | cheC497 |
|---|---|---|---|
| Mean speed (µm/s) | 14.2 ± 3.4 | 14.4 ± 3.9 | 20.0 ± 4.9 |
| Mean twiddle length (s) | 0.14 ± 0.19 | 0.14 ± 0.24 | 0.10 ± 0.13 |
| Mean run length (s) | 0.86 ± 1.18 | 0.42 ± 0.27 | 6.3 ± 5.2 |
| Mean change in direction, run to run (°) | 68 ± 36 | 74 ± 33 | 33 ± 15 |
| Mean change in direction during runs (°) | 23 ± 23 | 18 ± 23 | 35 ± 22 |
| Mean angular speed while twiddling (°/word) | 56 ± 29 | 54 ± 27 | 41 ± 32 |
| Mean angular speed while running (°/word) | 14 ± 9 | *see §4* | 9 ± 6 |

Run and twiddle length distributions are exponential (Fig. 4);
termination probability per unit time is constant (Poisson statistics).
The turn-angle distribution is skewed toward small angles
(mean 68°, SD 36°; random reorientation would give mean 90°, SD 39.2°;
Fig. 3). The shortest-twiddles-only subset gives mean 62 ± 26°.

Fig. 1 reports *individual* bacterium mean speeds (AW405: 21.2 µm/s,
26 runs, 29.5 s; cheC497: 31.3 µm/s, 1 run, 7.2 s) — individual, not
ensemble, values; do not substitute for the Table 1 means.

### 1.2 Table 2 — wild type swimming in gradients (OCR-verified rows)

Columns: Serine Control, Serine Gradient, Aspartate Control,
Aspartate Gradient.

| Quantity | Serine Control | Serine Gradient | Aspartate Control | Aspartate Gradient |
|---|---|---|---|---|
| Bacteria tracked | 11 | 34 | 23 | 24 |
| Total tracking time (min) | 7.1 | 14.8 | 11.1 | 11.0 |
| Mean run length (s) | **not recovered** | **not recovered** | **not recovered** | **not recovered** |
| Mean concentration (µM) | 0 | 9.5 ± 2.7 | 10 | 8.4 ± 2.0 |
| Mean distance from mouth of capillary (µm) | — | 577 ± 112 | — | 644 ± 88 |
| Mean (aC/ar)/C (mm⁻¹) | — | 2.5 ± 0.4 | — | 2.4 ± 0.4 |

Consistency checks: the aspartate control value 10 µM matches the
footnote (10⁻⁵ M aspartate added to the control suspension); the
gradient means (9.5, 8.4 µM) match the text "concentrations of order
10⁻⁵ M". The stray OCR values 0.4/0.3/0.2/0.1 are Fig. 4 axis ticks,
not table values. Mean speeds, twiddle lengths, direction changes and
angular speeds in gradients are stated to be "essentially identical" to
Table 1 (not tabulated).

### 1.3 Table 3 — runs up vs. down the gradient

| Quantity | Serine Up | Serine Down | Aspartate Up | Aspartate Down |
|---|---|---|---|---|
| Mean concentration (µM) | 10.0 ± 2.9 | 9.2 ± 2.6 | 8.8 ± 1.9 | 8.1 ± 1.9 |
| Mean run length (s) | 2.19 ± 3.43 | 1.40 ± 1.88 | 1.07 ± 1.80 | 0.80 ± 1.38 |
| Mean run length expected from control + Fig. 5 (s) | 1.48 | 1.45 | 0.82 | 0.82 |

Mean speed of up-gradient runs exceeds down-gradient runs by 2%
(serine) and 7% (aspartate). Down-gradient run-length distributions
match isotropic solutions at similar concentration (Fig. 6b); up-gradient
distributions are shifted to longer runs (Fig. 6c).

### 1.4 Gradient geometry and tracking conditions (direct)

- Capillary: radius r = 0.01 cm, source concentration Co = 2.0×10⁻³ M.
- Diffusion coefficients: D_serine = 1.0×10⁻⁵ cm²/s,
  D_aspartate = 0.89×10⁻⁵ cm²/s (in engine units: 60,000 and
  53,400 µm²/min).
- Tracking: 12.6 words/s (data points), 32.0 °C, viscosity 2.7 cp
  (Methocel 90 HG), chamber 2 mm diameter × 2 mm high.
- Run scoring: angular speed < 35°/word for three successive words;
  end of run at > 35°/word for two successive words, or > 35°/word for
  one word provided that the change in the average direction between
  successive pairs of words was also greater than 35° (both required).
- Uniform-solution experiments: bacteria diluted to absorbance 0.02
  (590 nm), mixed with equal volume of medium containing amino acid;
  Fig. 5 plots the ratio of mean run lengths with/without amino acid
  vs. concentration (serine and aspartate).
- Preliminary Pfeffer assays: response negligible at optical density
  0.1 (~10⁸ bacteria/ml); at optical densities of order 0.01 the
  response was proportional to optical density.

## 2. Derived estimates (not direct measurements)

- **Drift rates**: "If we assume that the run-length bias is
  proportional to cos θ (90° < θ < 180°), the drift rate in serine
  is about 2.0 µm/s, and the drift rate in aspartate is about
  0.9 µm/s." The authors state the data at hand are inadequate to
  determine the functional dependence of up-gradient run length on
  inclination. These are assumption-dependent estimates, not
  measurements. (Serine value is "in rough agreement" with
  Dahlquist, Lovely & Koshland 1972 for *Salmonella*.)
- **Table 3 "expected from control" row**: derived from Table 2
  control run lengths plus the Fig. 5 concentration dependence.
- **Linear-regression correlations** between run length and the
  concentration derivatives: coefficients ~0.12 ± 0.02 overall,
  ~0.19 ± 0.03 for up-gradient runs, −0.02 ± 0.02 for down-gradient
  runs. *Predictor list reconstructed from OCR-garbled text*
  (the OCR reads "−aC/ar, or −(oCjar)/C"; the intended set
  dC/dr, (dC/dr)/C, −dC/dt, −(dC/dt)/C is inferred from the
  Table 2 footnote definitions — plausible, not verified).
- **Serine secondary effects** (reported observations in the text,
  approximate — "about 40%", not derived calculations): mean speed
  +~40%; mean twiddle length, mean turn angle, and mean angular
  speed while running each −~40% with aspartate only a slight
  speed increase. (Listed here for completeness; these are direct
  reported observations, unlike the drift estimates above.)

## 3. Engine mapping

| Paper quantity | Engine parameter | Status |
|---|---|---|
| Speed 14.2 ± 3.4 µm/s (852 ± 204 µm/min) | motility.speed | Calibrated in probe run (§5) |
| Run length 0.86 s (0.0143333 min) | motility.persistence_time | Calibrated in probe run (§5) |
| Twiddle 0.14 s; instant reorientation in engine | — (no finite twiddle duration) | Capability gap; flagged |
| Turn-angle mean 68 ± 36° (skewed to small angles) | uniform redraw (measured mean 90.04°) | Capability gap: non-uniform reorientation deferred |
| D_serine 60,000 µm²/min | diffusion_coefficient | Calibrated in probe run (§5) |
| Mean C ≈ 9.5 µM (serine gradient) | normalized field, mean C = 1, faces 2 → 0; K = 1 ↔ ~9.5 µM | Assumed mapping; geometry differs (linear vs. capillary) |
| (aC/ar)/C ≈ 2.5 mm⁻¹ | linear gradient gives (dC/dx)/C = 3.33 mm⁻¹ at mean C = 1 (slope 2/600 µm) | Same order; not a fit |
| K, τ_a, α, p0 | half_saturation, adaptation_time, tumble_response, initial_adaptation | **Not reported by the paper**; placeholders (1, 0.05 min, 2, 0.5) retained and labeled |

## 4. OCR ambiguities and unverified items

1. **Table 2 mean run lengths (4 values)**: dropped by the OCR; the
   row label survives but no values. Not recovered from the OCR text
   or from any second source found. Bounded by the Table 3 up/down
   means (the overall gradient mean must lie between its up and down
   means). Pixel-level recovery was attempted (CCITT Group 4 decode
   of the scan via a libtiff-derived C decoder; page 3 confirmed as
   "502") but the table's location could not be isolated by line
   analysis — the left-column top is occupied by the 16-line Table 2
   footnote. Values must not be filled in by interpolation.
2. Page-1 fragment "(0.11 ± 0.18 s and 1.3 ± 2.1 s, respectively)"
   appears detached from its sentence in the OCR. Probable attribution:
   AW539 (aspartate-blind mutant) twiddle and run lengths (the
   preceding text states AW539 has "somewhat shorter twiddles and
   somewhat longer runs" than AW405, consistent with 0.11 < 0.14 s
   and 1.3 > 0.86 s). **Probable, not certain.**
3. unc602 mean angular speed while running OCRs as "6+61" — likely
   6 ± 6, unconfirmed.
4. Optical density: 0.02 (590 nm) for the Fig. 5 tracking-medium
   dilutions vs. "order 0.01" for the gradient/Pfeffer proportionality
   statement — different experiments; both recorded as stated.
5. Table 1 cheC497 run length "6.3± 5.2" and turn angle "33± 15":
   spacing artifacts in OCR; values consistent with the text
   ("Runs are long in cheC 497").

## 5. Calibrated probe runs (GPU, A40)

Probe model: wide domain [−300, 300] µm, 22³ = 10,648 cells,
faces ymin = 2 / ymax = 0, initial C = 1, dt_diffusion =
dt_mechanics = 0.0001, dt_phenotype = 0.001, seed 42, sensing
placeholders K = 1, τ_a = 0.05 min, α = 2, p0 = 0.5.
Paper-calibrated: speed 852 µm/min, persistence_time 0.0143333 min,
diffusion 60,000 µm²/min.

- **1.0 min** (`/tmp/bb_cal/run`): drift 3.44 µm/min,
  vector (−0.61, −3.33, −0.56) µm/min — y-dominant, up-gradient
  (toward the ymin face, value 2). All 10,648 cells matched.
- **2.0 min** (`/tmp/bb_cal/run2`, same seed 42): endpoint drift
  3.01 µm/min, vector (−0.40, −2.96, −0.33) µm/min. Per-interval
  drift over 0.25-min snapshots is consistently y-dominant and
  up-gradient (2.21, 3.90, 3.74, 5.05, 2.47, 3.88, 2.25, 3.27
  µm/min) with no growth trend. Doubling the horizon did not
  increase drift, so the field transient (equilibration time
  L²/D ≈ 6 min at paper D) is not the dominant cause of the gap.
  The paper's derived serine drift (~2.0 µm/s = 120 µm/min) is
  ~35–40× larger; (aC/ar)/C is the same order in both setups, so
  the gap is attributable to the uncalibrated sensing placeholders
  (K, τ_a, α, p0), which the paper does not report. Full
  calibration of the sensing law is evidence-gated.

- **Sensing-parameter discrimination** (1.0 min, seed 42,
  otherwise identical): α=4, τ_a=0.2 → drift 6.95 µm/min,
  vector (−0.30, −6.94, −0.21) (y-dominant, ~2× baseline);
  α=0 control → 0.89 µm/min, vector (−0.47, −0.43, −0.62)
  (no directional dominance — noise level). The sensing
  mechanism responds monotonically and the α=0 control confirms
  the drift is sensing-driven. But even the extreme
  (α=4, τ_a=0.2) setting reaches only ~6.9 µm/min, ~17× below
  the paper's cos-θ-inferred ~120 µm/min. The gap is therefore
  **not closable by parameter tuning** within the ranges the
  paper's qualitative evidence supports; it is structural
  (engine exponential-adaptation law vs. the paper's
  mechanism) or the paper's estimate is inflated by its
  cos-θ assumption. Next decision: implement a different
  sensing law only with new evidence, or record the drift
  magnitude as an unresolved discrepancy.

This probe is a calibration check on speed/persistence/diffusion
only. It is **not** a reproduction: the sensing parameters, twiddle
duration, and turn-angle distribution are uncalibrated or
unimplemented, and the Table 2 mean run lengths are unrecovered.
