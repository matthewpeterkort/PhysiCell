"""Split completed native cell cycles into G1, S, and post-S intervals."""

import argparse
from pathlib import Path

import pandas as pd


def phase_diagnostics(lifetimes, treatment_min):
    """Return event counts and intervals for lifetimes starting at or after treatment.

    Complete cycles exclude censored cells and divisions without recorded ordered
    phase transitions. Counts retain those exclusions so selection is visible.
    """
    cohort = lifetimes.loc[lifetimes.start_min >= treatment_min].copy()
    divided = cohort.loc[cohort.outcome == "division"].copy()
    times = divided[["start_min", "s_entry_min", "s_exit_min", "division_min"]]
    complete = times.notna().all(axis=1)
    ordered = ((times.start_min <= times.s_entry_min) & (times.s_entry_min <= times.s_exit_min)
               & (times.s_exit_min <= times.division_min))
    if (complete & ~ordered).any():
        raise ValueError("A completed cycle has out-of-order phase transitions")
    selected = divided.loc[complete & ordered].copy()
    for name, first, last in (("g1_h", "start_min", "s_entry_min"),
                              ("s_h", "s_entry_min", "s_exit_min"),
                              ("post_s_h", "s_exit_min", "division_min"),
                              ("sg2_h", "s_entry_min", "division_min")):
        selected[name] = (selected[last] - selected[first]) / 60
    if "synthesis_min" in selected:
        valid = selected.synthesis_min.notna()
        invalid = valid & ((selected.synthesis_min < selected.s_entry_min)
                           | (selected.synthesis_min > selected.s_exit_min))
        if invalid.any():
            raise ValueError("Synthesis starts outside the S phase")
        selected["s_entry_to_synthesis_min"] = selected.synthesis_min - selected.s_entry_min
        selected["synthesis_to_s_exit_h"] = (selected.s_exit_min - selected.synthesis_min) / 60
    counts = {"starts_at_or_after_treatment": len(cohort), "divided": len(divided),
              "incomplete_divisions": int((~complete).sum()), "complete_cycles": len(selected)}
    return counts, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lifetimes", type=Path)
    parser.add_argument("--treatment-min", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts, cycles = phase_diagnostics(pd.read_csv(args.lifetimes), args.treatment_min)
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame([counts]).to_csv(args.output / "eligibility.csv", index=False)
    cycles.to_csv(args.output / "completed-cycles.csv", index=False)
    columns = ["g1_h", "s_h", "post_s_h", "sg2_h"]
    columns += [name for name in ("s_entry_to_synthesis_min", "synthesis_to_s_exit_h") if name in cycles]
    cycles[columns].describe(percentiles=[.1, .5, .9]).to_csv(args.output / "phase-summary.csv")
    print(counts)
    print(cycles[columns].describe(percentiles=[.1, .5, .9]).to_string())


if __name__ == "__main__":
    main()
