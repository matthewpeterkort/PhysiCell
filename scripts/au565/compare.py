"""Reconstruct Gross et al. AU565 readouts and compare frozen PhysiCell results."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from ledger import drug_ledger, field_ledger, native_lifetimes
from physicell.analysis.receipts import check_case, check_study
from physicell.study_profiles import fingerprint
from reference import (
    DOSES,
    DURATIONS,
    IMPORTER,
    POPULATION,
    WORKBOOKS,
    durations,
    lineage_summary,
    lineages,
    population,
)
from scipy.stats import wasserstein_distance

matplotlib.use("Agg")
from matplotlib import pyplot as plt

METRICS = {"relative_population": "N / N₀", "sg2_fraction": "S/G2 (%)"}
WINDOWS = {"0–12 h": (0, 720), "12 h": (720, 720), "before refresh": (2850, 2850),
           "after refresh": (2940, 2940), "95 h": (5700, 5700), "0–95 h": (0, 5700)}
KEYS = ["dose_nM", "replicate", "minutes_since_dosing"]


def read_run(roots):
    """Accept collected studies or independent workers with verified case receipts."""
    tables, tracks, ledger, balances, hashes = [], [], [], [], {}
    design = None
    baselines = {}
    for root in roots:
        manifest = root / "study.json"
        collected = (root / "complete.json").exists()
        checksum = check_study(manifest) if collected else fingerprint(manifest)
        metadata = json.loads(manifest.read_text())
        protocol = metadata["protocol"]
        observation = metadata["observation"]
        signature = (metadata["binary_sha256"], metadata["backend"], observation,
                     {k: v for k, v in protocol.items() if k not in ("wells", "replicate_inputs")})
        if design is not None and design != signature:
            raise ValueError("Use a common executable, protocol and observation policy")
        design = signature
        for case in metadata["cases"]:
            folder = root / case["path"]
            receipt = check_case(root, case, checksum, required=collected)
            if receipt is None:
                continue
            if receipt.get("tables_version") != 2:
                raise ValueError(f"Case receipt does not verify lineage inputs at {folder}; rerun the case")
            for name, key in (("model.yaml", "model_sha256"), ("coverage.json", "coverage_sha256")):
                if fingerprint(folder / name) != case[key]:
                    raise ValueError(f"Changed {name} in {folder}")
            table = folder / "predictions.csv"
            if fingerprint(table) != receipt["predictions_sha256"]:
                raise ValueError(f"Predictions changed in {folder}")
            rows = pd.read_csv(table)
            sample = rows[rows.field == "sampled"]
            views = {view["name"] for view in observation["fields"]}
            if (len(views) != 4 or set(rows.field) != views | {"well", "sampled"}
                    or not sample.field_count.eq(4).all() or not sample.available.all()
                    or set(sample.minutes_since_dosing) != set(observation["sample_times_min"])):
                raise ValueError(f"Missing scheduled four-field observation in {folder}")
            origin = sample[sample.minutes_since_dosing == 0]
            if (len(origin) != 1 or not origin.exchange_side.eq("post_exchange").all()
                    or origin.cells_carried.any() or not origin.relative_population.eq(1).all()):
                raise ValueError(f"Expected one observed post-exchange baseline in {folder}")
            dose = float(origin.dose_drug_nM.iloc[0])
            rep = int(case["replicate"])
            if (rep not in (1, 2, 3) or dose not in DOSES
                    or case["well"] != f"R{rep}-T{DOSES.index(dose)+1}"
                    or not sample.control.eq(f"R{rep}-T1").all()):
                raise ValueError(f"Unexpected AU565 well mapping in {folder}")
            baseline = case["seed"], case["plating_input"], case["volume_ml"]
            if baselines.setdefault(rep, baseline) != baseline:
                raise ValueError(f"Unmatched replicate inputs in {folder}")
            tables.append(sample)
            native = native_lifetimes(folder, protocol)
            tracks.extend(simulated_lineages(folder, protocol, observation, case, native))
            ledger.extend(field_ledger(folder, case, protocol, rows, native))
            balances.append(drug_ledger(folder, case))
            hashes[case["well"]] = checksum
    if not tables:
        raise ValueError("No completed AU565 cases in the supplied studies")
    sampled = pd.concat(tables, ignore_index=True).rename(columns={"dose_drug_nM": "dose_nM"})
    if sampled.duplicated(KEYS).any() or sampled.empty:
        raise ValueError("Use a single matched AU565 study with one seed per replicate")
    if set(sampled.replicate) != set(sampled.loc[sampled.dose_nM == 0, "replicate"]):
        raise ValueError("Supply the matched vehicle for each simulated replicate")
    provenance = dict(studies=hashes, binary=metadata["binary_sha256"],
                      exposure_h=(protocol["end_min"] - protocol["treatment_min"]) / 60,
                      plated_cells=protocol["plated_cells"], backend=metadata["backend"])
    return sampled, pd.DataFrame(tracks), pd.DataFrame(ledger), pd.concat(balances, ignore_index=True), provenance


def simulated_lineages(folder, protocol, observation, case, native):
    # A cell's native generation may already be nonzero in the first image.
    # Count generations relative to the start of each field's tracked cohort.
    start = protocol["treatment_min"]
    well = next(w for w in protocol["wells"] if w["name"] == case["well"])
    events = native[["start_min", "s_entry_min", "division_min"]].rename(columns={"start_min": "birth_min"})
    for view in observation["fields"]:
        field = view["name"]
        lives = pd.read_csv(folder / f"observed_lifetimes_{field}.csv", dtype={"cell_id": "Int64",
                            "generation": "Int64", "parent_id": "Int64", "parent_generation": "Int64"})
        lives = lives.join(events, on=["cell_id", "generation"], validate="many_to_one")
        if lives.birth_min.isna().any():
            raise ValueError(f"Observed cell missing from native history in {folder}/{field}")
        seen = {}
        for life in lives.sort_values("start_min", kind="stable").itertuples():
            if pd.notna(life.excluded_reason):
                continue
            if life.start_min == start and not (life.death_onset_min <= start):
                generation = 0
                family = life.cell_id
            elif (life.parent_id, life.parent_generation) in seen:
                family, previous = seen[life.parent_id, life.parent_generation]
                generation = previous + 1
            else:
                continue
            seen[life.cell_id, life.generation] = family, generation
            end = life.end_min
            outcome = "division" if life.end_reason == "division" else "censored"
            if pd.notna(life.visible_death_min):
                end = life.visible_death_min
                outcome = "death"
            first_s = life.first_s_bin_min
            g1 = (first_s - life.start_min) / 60 if pd.notna(life.last_g1_min) else np.nan
            # The first image can contain left-censored founders. Only match complete daughters.
            complete = generation == 1 and outcome == "division"
            if complete and not (life.birth_min <= life.s_entry_min <= life.division_min <= end):
                raise ValueError(f"Invalid native daughter transitions in {folder}/{field} for {life.cell_id}")
            yield dict(dose_nM=well["doses_nM"]["drug"], replicate=int(case["replicate"]),
                       field=field, lineage=family, cell=life.cell_id, mother=life.parent_id,
                       generation=generation, native_generation=life.generation,
                       start_h=(life.start_min-start)/60, end_h=(end-start)/60,
                       g1_h=g1, sg2_h=(end-first_s)/60, outcome=outcome,
                       native_g1_h=(life.s_entry_min-life.birth_min)/60 if complete else np.nan,
                       native_sg2_h=(life.division_min-life.s_entry_min)/60 if complete else np.nan,
                       initial_phase="SG2" if first_s == life.start_min else "G1" if pd.notna(life.last_g1_min) else None)


def daughter_phases(tracks):
    """Keep daughters classified as S/G2 from birth in the denominator."""
    for (dose, rep), group in tracks.groupby(["dose_nM", "replicate"]):
        first = group[group.generation == 1]
        divisions = first[first.outcome == "division"]
        paired = divisions.dropna(subset=["g1_h", "sg2_h"])
        yield dict(dose_nM=dose, replicate=rep, daughters=len(first), divided=len(divisions),
                   first_image_sg2=divisions.initial_phase.eq("SG2").sum(), paired=len(paired),
                   native_g1_h=divisions.native_g1_h.mean(), native_sg2_h=divisions.native_sg2_h.mean(),
                   paired_native_g1_h=paired.native_g1_h.mean(), paired_reporter_g1_h=paired.g1_h.mean(),
                   paired_native_sg2_h=paired.native_sg2_h.mean(), paired_reporter_sg2_h=paired.sg2_h.mean())


def population_scores(observed, simulated):
    """Compare means and matched dose contrasts using one vote per biological replicate."""
    for metric in METRICS:
        scale = 100 if metric == "sg2_fraction" else 1
        ref = observed.pivot(index="minutes_since_dosing", columns=["dose_nM", "replicate"], values=metric) * scale
        pred = simulated.pivot(index="minutes_since_dosing", columns=["dose_nM", "replicate"], values=metric) * scale
        pred = pred.reindex_like(ref)
        for dose in DOSES:
            for contrast in (False, True) if dose else (False,):
                obs = ref[dose] - ref[0] if contrast else ref[dose]
                sim = pred[dose] - pred[0] if contrast else pred[dose]
                for window, (lo, hi) in WINDOWS.items():
                    values = obs.loc[lo:hi].dropna()
                    predictions = sim.loc[values.index]
                    mean = values.mean(axis=1)
                    # For n replicates, x_i - mean(others) = (x_i - mean) * n/(n-1).
                    n = values.shape[1]
                    limit = values.sub(mean, axis=0).abs().mean().max() * n / (n-1)
                    complete = predictions.notna().all(axis=1)
                    error = (predictions.mean(axis=1) - mean).abs().mean() if complete.all() else np.nan
                    yield dict(dose_nM=dose, metric=metric, contrast="minus_vehicle" if contrast else "absolute",
                               window=window, reference_frames=len(values), matched_frames=complete.sum(),
                               tolerance=limit, error=error,
                               result="blocked" if pd.isna(error) else "pass" if error <= limit else "fail")


def complete_cycles(cells):
    return cells[(cells.generation == 1) & (cells.outcome == "division")].dropna(subset=["g1_h", "sg2_h"])


def compare_durations(workbook, tracks, simulated):
    for dose, group in workbook.groupby("dose_nM"):
        paired = group[group.status == "complete"]
        for label, table in (("tHMM", tracks), ("PhysiCell", simulated)):
            if table is None:
                continue
            sample = complete_cycles(table[table.dose_nM == dose])
            result = dict(dose_nM=dose, rows=len(group), complete=len(paired), comparison=label,
                          sample_pairs=len(sample), correlation=paired.g1_h.corr(paired.sg2_h),
                          sample_correlation=sample.g1_h.corr(sample.sg2_h) if len(sample) > 1 else np.nan,
                          status="diagnostic only, workbook has no replicate or lineage identifiers")
            for phase in ("g1_h", "sg2_h"):
                result[phase] = paired[phase].mean()
                result[f"sample_{phase}"] = sample[phase].mean()
                result[f"wasserstein_{phase}"] = (wasserstein_distance(paired[phase], sample[phase])
                                                    if len(sample) else np.nan)
            yield result


def lineage_scores(reference, predictions):
    """The independently released cohorts can diagnose a discrepancy even with unresolved panel identity."""
    for dose in (0, 5, 10):
        ref = reference[reference.dose_nM == dose]
        pred = predictions[predictions.dose_nM == dose]
        samples = [ref[ref.replicate == i] for i in (1, 2, 3)]
        for metric in ("g1_h", "sg2_h", "correlation", "deaths_per_start"):
            def distance(left, right):
                if metric == "deaths_per_start":
                    def deaths(frame):
                        return ((frame.outcome == "death") & (frame.end_h <= 96)).sum() / (frame.generation == 0).sum()
                    return abs(deaths(left) - deaths(right))
                a, b = complete_cycles(left), complete_cycles(right)
                if a.empty or b.empty:
                    return np.nan
                if metric == "correlation":
                    if min(len(a), len(b)) < 2:
                        return np.nan
                    return abs(a.g1_h.corr(a.sg2_h) - b.g1_h.corr(b.sg2_h))
                return wasserstein_distance(a[metric], b[metric])

            limit = np.max([distance(sample, ref[ref.replicate != i]) for i, sample in enumerate(samples, 1)])
            error = distance(pred, ref) if set(pred.replicate) == {1, 2, 3} else np.nan
            yield dict(dose_nM=dose, metric=metric, tolerance=limit, error=error,
                       diagnostic="blocked" if pd.isna(error) or pd.isna(limit) else "pass" if error <= limit else "fail",
                       figure_3="blocked: cohort provenance")


def plot_population(observed, predictions, output):
    doses = sorted(predictions.dose_nM.unique()) if predictions is not None else DOSES
    horizon = 96 if predictions is None else predictions.minutes_since_dosing.max() / 60
    if horizon == 95.5:
        horizon = 96
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.91, len(doses)))
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for dose, color in zip(doses, colors, strict=True):
            for table, style in ((observed, "-"), (predictions, "--")):
                if table is None:
                    continue
                rows = table[table.dose_nM == dose]
                curve = rows.groupby("minutes_since_dosing")[metric].mean().reindex(range(0, 5731, 30))
                curve = curve.loc[:horizon*60]
                ax.plot(curve.index / 60, curve * (100 if metric == "sg2_fraction" else 1),
                        style, color=color, label=f"{dose:g} nM" if style == "-" else None, lw=1.55)
        if horizon > 48:
            ax.axvline(48, color="#788799", ls=":", lw=1.25)
        ax.set(ylabel=label, xlim=(0, horizon), xticks=np.linspace(0, horizon, 9))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=4, loc="upper left", frameon=False)
    axes[1].set_xlabel("Hours since dosing")
    caption = "Observed mean" if predictions is None else "Observed mean (solid) and simulation (dashed)"
    fig.suptitle(f"AU565  /  Gemcitabine     {caption}" + ("     ·     Refresh at 48 h" if horizon > 48 else ""))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_lineages(reference, predicted, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for dose, color in zip((0, 5, 10), ("#426490", "#25826f", "#b54c3a"), strict=True):
        for table, style in ((reference, "-"), (predicted, "--")):
            if table is None:
                continue
            group = table[table.dose_nM == dose]
            if group.empty:
                continue
            paired = complete_cycles(group)
            for ax, key in zip(axes[0], ("g1_h", "sg2_h"), strict=True):
                durations = np.sort(paired[key])
                if len(durations):
                    ax.step(durations, np.arange(1, len(durations)+1) / len(durations), where="post",
                            color=color, ls=style, label=f"{dose} nM" if style == "-" else None)
            deaths = np.sort(group.loc[(group.outcome == "death") & (group.end_h <= 96), "end_h"])
            axes[1, 0].step([0, *deaths, 96], np.r_[0, np.arange(1, len(deaths)+1), len(deaths)] /
                            (group.generation == 0).sum(), where="post", color=color, ls=style)
            if dose != 5:
                axes[1, 1].scatter(paired.g1_h, paired.sg2_h, color=color, alpha=.45,
                                   s=13, marker="o" if style == "-" else "x")
    for ax, xlabel, ylabel in zip(axes.flat, ("G1 (h)", "S/G2 (h)", "Hours since dosing", "G1 (h)"),
                                  ("Cumulative fraction", "Cumulative fraction", "Deaths per starting cell",
                                   "S/G2 (h)"), strict=True):
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 96))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    overlay = "   ·   Dashed lines and × show simulation" if predicted is not None else ""
    fig.suptitle(f"AU565  /  Independent tHMM tracks, first complete cycles and observed deaths{overlay}")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True, help="DrugResponseModel.jl/data/AU565_round1")
    parser.add_argument("--durations", type=Path, required=True, help="DrugResponseModel.jl/data/CCDurations.xlsx")
    parser.add_argument("--thmm", type=Path, required=True, help="Pinned tHMM checkout")
    parser.add_argument("--run", type=Path, nargs="+", help="Study folders with complete or individual case receipts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = population(args.population)
    workbook = durations(args.durations)
    tracks = lineages(args.thmm)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    ref.to_csv(dest / "population.csv", index=False)
    workbook.to_csv(dest / "durations.csv", index=False)
    ref.melt(id_vars=["well", "field", "minutes_since_dosing"], value_vars=list(METRICS),
             var_name="metric", value_name="observed").to_csv(dest / "observations.csv", index=False)
    tracks.to_csv(dest / "lineages.csv", index=False)
    lineage_summary(tracks).to_csv(dest / "lineage-summary.csv", index=False)
    provenance = dict(population=POPULATION, durations=DURATIONS, importer=IMPORTER, workbooks=WORKBOOKS,
                      lineage_status="Independent diagnostic only. Exact Figure 3 cohort unresolved.")
    simulated = simulated_tracks = None
    if args.run:
        simulated, simulated_tracks, ledger, balances, identity = read_run(args.run)
        provenance.update(identity)
        ledger.to_csv(dest / "field-ledger.csv", index=False)
        balances.to_csv(dest / "drug-ledger.csv", index=False)
        simulated.to_csv(dest / "predicted.csv", index=False)
        if not simulated_tracks.empty:
            simulated_tracks.to_csv(dest / "predicted-lineages.csv", index=False)
            pd.DataFrame(daughter_phases(simulated_tracks)).to_csv(dest / "daughter-phases.csv", index=False)
            lineage_summary(simulated_tracks).to_csv(dest / "predicted-lineage-summary.csv", index=False)
            if identity["exposure_h"] >= 96:
                pd.DataFrame(lineage_scores(tracks, simulated_tracks)).to_csv(dest / "lineage-errors.csv", index=False)
            else:
                simulated_tracks = None
        else:
            simulated_tracks = None
    scores = pd.DataFrame(population_scores(ref, simulated if simulated is not None else ref.iloc[:0]))
    scores.to_csv(dest / "population-errors.csv", index=False)
    pd.DataFrame(compare_durations(workbook, tracks, simulated_tracks)).to_csv(dest / "duration-errors.csv", index=False)
    plot_population(ref, simulated, dest / "population.png")
    plot_lineages(tracks, simulated_tracks, dest / "lineages.png")
    (dest / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(dest, scores.result.value_counts().to_dict() if args.run else "Reference and tolerances only")


if __name__ == "__main__":
    main()
