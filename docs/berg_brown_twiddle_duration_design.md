# Design: finite twiddle duration for temporal chemotaxis

Status: **design only — no engine code changed.** Follows the
`resident_temporal_adaptation` pattern. Awaits user authorization
before implementation (stateful change; checkpoint surface).

## Paper evidence

Table 1: wild-type mean twiddle length 0.14 ± 0.19 s; twiddle
length distribution exponential (Fig. 4a); termination probability
per unit time constant (Poisson). "The speed is nearly uniform
during runs, but the bacteria slow down or stop on twiddling
(Fig. 2)." Current engine: redraws are instantaneous — heading
changes with no pause, duty cycle of motion 100% vs. the paper's
~0.86/(0.86+0.14) ≈ 86%.

## Why this is not the drift-gap fix

Twiddle duration scales effective speed by ~0.86 and slightly
changes the run-length statistics observed in snapshots; it cannot
explain the ~17× drift-magnitude gap (the sensing law is the
evidence-gated item). Value: fidelity of the run/twiddle
alternation and of Fig. 2-style speed traces, not drift magnitude.

## Owner and boundary

- **Quantity**: `twiddle_time` (time units, mean of the exponential
  twiddle duration; 0 or absent = current instant redraw). Per
  cell type, like `adaptation_time`.
- **State**: a new `resident_temporal_twiddle` slot column (see
  below), owned beside `mechanics/state/temporal.h`.
- **Kernel semantics**: on a tumble event, instead of redrawing
  immediately, enter twiddle: velocity zeroed, a remaining-time
  value drawn from Exp(mean = twiddle_time). While twiddling,
  adaptation continues to update (assumption — the paper does not
  state whether chemoreception pauses during twiddles; record it).
  When remaining time expires, redraw via the existing
  uniform/VMF path. No tumble events are sampled while twiddling.
- **State representation**: one `slot_column<real>` holding
  remaining twiddle time; 0 = not twiddling (no separate flag).
  This mirrors `resident_temporal_adaptation` exactly:
  value/assign/seed (0)/change_type (clear on type change)/
  inherit (relocate on division)/capture/checkpoint via
  `temporal_adaptation_binding`-style `column_binding`.
- **Input**: append `twiddle_time:double = null` to
  `TemporalChemotaxis` (schema + generated C++/YAML/Python,
  hand-edited as before — pinned flatc unavailable). Validate
  finite and nonnegative; default 0 = disabled, bit-identical to
  current behavior (no state allocated when all types have
  twiddle_time == 0 — follow the `enabled()`/binding gating of
  the adaptation column).
- **Snapshot/checkpoint**: new readout column + checkpoint
  stream entry; version policy per skill §5 (append-only; old
  checkpoints without the column restore as twiddle_time = 0 —
  confirm against `checkpoint.cpp` restore code at implementation
  time; if the format cannot tolerate absence, gate on a schema
  version bump instead).

## Verification

- Primitive: exponential draw mean/variance from the host test
  (deterministic midpoint sampling of -mean*log(1-u)).
- Kernel: uniform-field run — twiddle fraction of time ≈
  mean_twiddle / (mean_run + mean_twiddle); run-length mean
  unchanged (persistence_time); heading-change intervals show
  pauses (velocity zero between redraws).
- Disabled case: twiddle_time = 0 gradient probe bit-identical
  to the current 3.435402 µm/min baseline.
- Lifecycle: division inherits remaining time (relocate);
  type change clears; restart restores the column.
- Backend: CUDA GPU suite + CPU build; checkpoint round-trip test.

## Out of scope

- Sensing-law change (drift magnitude) — separate, evidence-gated.
- Twiddle speed profile (partial slowdown vs. full stop): the
  paper says "slow down or stop"; the design zeroes velocity
  (stop) as the simplest reading; a partial-speed variant needs
  evidence the OCR does not provide.
