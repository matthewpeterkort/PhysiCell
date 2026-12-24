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


def sampled_phases(native, fields, observation):
    """Pool the pilot's equal-weight fields on acquired images only, at each recorded cutoff."""
    reporter = observation["reporter"]
    if (not reporter or reporter["threshold_bins"] != {"below": "sg2", "at_or_above": "g1"}
            or observation["bins"] != {"g1": ["G1"], "sg2": ["S", "G2", "M"]}
            or any(weight != 1 for weight in observation["field_weights"].values())):
        raise ValueError("Expected AU565 reporter bins and equal field weights")
    primary = reporter["threshold"]
    keys = ["time_min", "field"]
    index = pd.MultiIndex.from_product(
        [fields.time_min.unique(), fields.field.unique(), [primary, *observation["summary"]["thresholds"]],
         ["G1", "S", "G2", "M"]], names=[*keys, "threshold", "phase"])
    # The runner also records native frames during the acquisition gap.
    if native.duplicated(index.names).any():
        raise ValueError("Duplicate native phase cross-tabulation")
    cells = native.set_index(index.names).reindex(index).reset_index()
    counts = cells[["native_live", "valid", "below", "at_or_above"]]
    if (counts.isna().any().any() or (counts < 0).any().any()
            or (cells.valid > cells.native_live).any()
            or not (cells.below + cells.at_or_above).eq(cells.valid).all()):
        raise ValueError("Missing or inconsistent native phase cross-tabulation")
    post = cells.phase != "G1"
    cells["native_sg2m"] = cells.native_live.where(post, 0)
    cells["valid_sg2m"] = cells.valid.where(post, 0)
    cells["g1_called_sg2"] = cells.below.where(~post, 0)
    cells["sg2m_called_g1"] = cells.at_or_above.where(post, 0)
    totals = cells.groupby([*keys, "threshold"]).sum(numeric_only=True).reset_index()
    check = totals.merge(fields, on=keys, validate="many_to_one")
    if (not check.native_live.eq(check.live_cells).all() or not check.valid.eq(check.classified_nuclei).all()
            or ((check.threshold == primary) & (check.below != check.phase_sg2_count)).any()):
        raise ValueError("Reporter and native counts disagree with field predictions")
    pooled = totals.drop(columns="field").groupby(["time_min", "threshold"]).sum().reset_index()
    pooled["primary"] = pooled.threshold == primary
    pooled["native_sg2m_fraction"] = pooled.native_sg2m / pooled.native_live
    pooled["classified_native_sg2m_fraction"] = pooled.valid_sg2m / pooled.valid
    pooled["reporter_sg2_fraction"] = pooled.below / pooled.valid
    return pooled


if __name__ == "__main__":
    main()
