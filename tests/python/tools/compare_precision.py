"""Compare one identical deterministic batch through FP64 and FP32 builds.

The bounds are fixed before observing either executable. The no-cell field has
zero-flux boundaries and no decay, so its analytic long-time state is its
conserved mean. The smallest nonzero discrete Neumann mode has eigenvalue
2*(1-cos(pi/17)); with c1=0.1, 10,000 implicit LOD steps damp it below 1e-14.

For diffusion, a voxel participates in about five rounded operations per axis
per step. 10,000 * 3 axes * 5 * float unit roundoff is 0.009. The 1% per-build
mass bound and 2% cross-build field bounds allow this coherent-roundoff
envelope plus solver residual, while rejecting percent-scale discrepancies.
The one-step volume update uses 5e-6 scaled error. Hill/rule response has a
maximum logistic slope of 1/4, and power 100 can amplify input-log rounding by
100, so 5e-5 absolute error is a conservative bound over the chosen grid.
Fixed-duration lifecycle decisions may differ only inside one dt of the
half-step transition threshold, which corresponds to at most one phenotype
step as required by the plan.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

NX, NY, NZ = 17, 13, 11
DIFFUSION_COUNT = NX * NY * NZ
RULE_COUNT = 12 * 12 * 6
VOLUME_COUNT = 128 * 15
LIFECYCLE_COUNT = 4 * 5

DIFFUSION_L2_LIMIT = 0.02
DIFFUSION_LINF_LIMIT = 0.02
MASS_DRIFT_LIMIT = 0.01
CROSS_MASS_LIMIT = 0.02
RULE_ABS_LIMIT = 5e-5
VOLUME_SCALED_LIMIT = 5e-6


def load_run(executable: Path) -> dict[str, object]:
    completed = subprocess.run([str(executable)], capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"{executable} failed ({completed.returncode}):\n{completed.stderr}")

    samples: dict[str, dict[int, float]] = {"diffusion": {}, "rule": {}, "volume": {}}
    lifecycle: dict[int, tuple[int, float, float, float]] = {}
    metadata: tuple[str, int] | None = None
    mass: tuple[float, float] | None = None
    sentinel = False
    for line_number, line in enumerate(completed.stdout.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        try:
            if kind == "META" and len(fields) == 3:
                metadata = (fields[1].lower(), int(fields[2]))
            elif kind == "SAMPLE" and len(fields) == 4:
                kernel, raw_index, raw_value = fields[1:]
                index, value = int(raw_index), float(raw_value)
                if not math.isfinite(value):
                    raise ValueError(f"nonfinite {kernel} value at index {index}")
                if index in samples[kernel]:
                    raise ValueError(f"duplicate {kernel} sample at index {index}")
                samples[kernel][index] = value
            elif kind == "LIFE" and len(fields) == 6:
                index, decision = int(fields[1]), int(fields[2])
                previous, duration, dt = map(float, fields[3:])
                if index in lifecycle or decision not in (0, 1):
                    raise ValueError(f"invalid lifecycle row at index {index}")
                if not all(math.isfinite(x) for x in (previous, duration, dt)):
                    raise ValueError(f"nonfinite lifecycle input at index {index}")
                lifecycle[index] = (decision, previous, duration, dt)
            elif kind == "MASS" and len(fields) == 3:
                mass = (float(fields[1]), float(fields[2]))
                if not all(math.isfinite(x) for x in mass):
                    raise ValueError("nonfinite diffusion mass")
            elif kind == "SENTINEL" and fields == ["SENTINEL", "1"]:
                sentinel = True
            else:
                raise ValueError(f"unexpected output row {line_number}: {line}")
        except (IndexError, KeyError, ValueError) as error:
            raise ValueError(f"{executable}, output line {line_number}: {error}") from error

    expected_counts = {"diffusion": DIFFUSION_COUNT, "rule": RULE_COUNT, "volume": VOLUME_COUNT}
    if metadata is None or metadata[0] not in {"host", "cuda", "sycl"}:
        raise ValueError(f"{executable} did not identify its backend")
    if mass is None or not sentinel or len(lifecycle) != LIFECYCLE_COUNT:
        raise ValueError(f"{executable} omitted mass, sentinel, or lifecycle output")
    for kernel, count in expected_counts.items():
        if set(samples[kernel]) != set(range(count)):
            raise ValueError(f"{executable} returned an incomplete {kernel} batch")
    if set(lifecycle) != set(range(LIFECYCLE_COUNT)):
        raise ValueError(f"{executable} returned noncontiguous lifecycle samples")
    return {"metadata": metadata, "samples": samples, "lifecycle": lifecycle, "mass": mass}


def max_scaled_error(reference: dict[int, float], candidate: dict[int, float]) -> float:
    return max(abs(candidate[i] - value) / max(1.0, abs(value)) for i, value in reference.items())


def compare(reference_path: Path, candidate_path: Path) -> None:
    reference = load_run(reference_path)
    candidate = load_run(candidate_path)
    if reference["metadata"][0] != candidate["metadata"][0]:
        raise ValueError("FP32 and FP64 executables used different backends")
    if reference["metadata"][1] != 64 or candidate["metadata"][1] != 32:
        raise ValueError(
            f"expected FP64 then FP32 builds, got {reference['metadata']} and {candidate['metadata']}"
        )

    ref_samples = reference["samples"]
    test_samples = candidate["samples"]
    ref_field = ref_samples["diffusion"]
    test_field = test_samples["diffusion"]
    denominator = math.fsum(value * value for value in ref_field.values())
    relative_l2 = math.sqrt(
        math.fsum((test_field[i] - value) ** 2 for i, value in ref_field.items()) / denominator
    )
    reference_linf = max(abs(value) for value in ref_field.values())
    relative_linf = max(abs(test_field[i] - value) for i, value in ref_field.items()) / reference_linf
    ref_initial, ref_final = reference["mass"]
    test_initial, test_final = candidate["mass"]
    ref_drift = abs(ref_final - ref_initial) / ref_initial
    test_drift = abs(test_final - test_initial) / test_initial
    cross_mass = abs(test_final - ref_final) / ref_final

    analytic_mean = ref_initial / DIFFUSION_COUNT
    analytic_linf = max(abs(value - analytic_mean) for value in ref_field.values()) / analytic_mean
    print(f"diffusion relative L2 {relative_l2:.6g} (limit {DIFFUSION_L2_LIMIT:g})")
    print(f"diffusion relative L-infinity {relative_linf:.6g} (limit {DIFFUSION_LINF_LIMIT:g})")
    print(
        f"diffusion relative mass drift FP64 {ref_drift:.6g}, FP32 {test_drift:.6g} (limit {MASS_DRIFT_LIMIT:g})"
    )
    print(f"diffusion cross-build mass difference {cross_mass:.6g} (limit {CROSS_MASS_LIMIT:g})")
    print(f"FP64 distance from analytic zero-flux mean {analytic_linf:.6g} (limit 1e-9)")
    if relative_l2 > DIFFUSION_L2_LIMIT or relative_linf > DIFFUSION_LINF_LIMIT:
        raise ValueError("diffusion field exceeded its cross-precision bound")
    if max(ref_drift, test_drift) > MASS_DRIFT_LIMIT or cross_mass > CROSS_MASS_LIMIT:
        raise ValueError("diffusion mass balance exceeded its bound")
    if analytic_linf > 1e-9:
        raise ValueError("FP64 zero-flux field did not reach the analytic conserved mean")

    rule_error = max(abs(test_samples["rule"][i] - value) for i, value in ref_samples["rule"].items())
    volume_error = max_scaled_error(ref_samples["volume"], test_samples["volume"])
    print(f"Hill/rule maximum absolute error {rule_error:.6g} (limit {RULE_ABS_LIMIT:g})")
    print(f"volume ODE maximum scaled error {volume_error:.6g} (limit {VOLUME_SCALED_LIMIT:g})")
    if rule_error > RULE_ABS_LIMIT:
        raise ValueError("Hill/rule result exceeded its absolute error bound")
    if volume_error > VOLUME_SCALED_LIMIT:
        raise ValueError("volume ODE exceeded its scaled error bound")

    ref_lifecycle = reference["lifecycle"]
    test_lifecycle = candidate["lifecycle"]
    mismatches = []
    for index, (ref_decision, previous, duration, dt) in ref_lifecycle.items():
        test_decision, _, _, _ = test_lifecycle[index]
        if ref_decision != test_decision:
            threshold_distance = abs(previous + dt - (duration - 0.5 * dt))
            if threshold_distance > dt:
                raise ValueError(f"lifecycle transition differed by more than one step at sample {index}")
            mismatches.append(index)
    print(
        f"fixed-duration lifecycle decisions differ in {len(mismatches)} of {LIFECYCLE_COUNT} samples; each is within one phenotype step"
    )


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: python3 tests/python/tools/compare_precision.py FP64_EXECUTABLE FP32_EXECUTABLE", file=sys.stderr)
        return 2
    try:
        compare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    except (OSError, RuntimeError, ValueError, ZeroDivisionError) as error:
        print(f"precision comparison failed: {error}", file=sys.stderr)
        return 1
    print("FP32 deterministic kernel bounds passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
