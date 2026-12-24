"""Measure dose transfer within the AU565 release. Never update a PhysiCell parameter here."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

TIMES = "minutes_since_dosing"
OUTCOMES = {"relative_population": "Growth (×)", "sg2_fraction": "S/G2 (%)",
            "division": "First division (%)", "death": "Death before division (%)"}


def incidence(cells, minutes):
    """Cumulative incidence for competing events in the first visible cohort, by replicate."""
    founders = cells[cells.generation == 0]
    for (dose, rep), group in founders.groupby(["dose_nM", "replicate"]):
        if group.end_h.isna().any() or not group.start_h.eq(0).all():
            raise ValueError("First-event follow-up requires a common dosing origin and recorded end times")
        events = pd.crosstab(group.end_h * 60, group.outcome)
        risk = events.sum(axis=1)[::-1].cumsum()[::-1]
        hazards = events.reindex(columns=["division", "death"], fill_value=0).div(risk, axis=0)
        before = (1 - hazards.sum(axis=1)).cumprod().shift(fill_value=1)
        curve = hazards.mul(before, axis=0).cumsum().reindex(minutes, method="ffill").fillna(0)
        if events.index.max() < minutes.max() and before.iloc[-1] > 0 and "censored" in events:
            if events.censored.iloc[-1] > 0:
                raise ValueError(f"Missing first-event follow-up in replicate {rep} at {dose} nM")
        yield curve.reset_index().assign(dose_nM=dose, replicate=rep)


def hill(training):
    """Fit a shared dose dependence with a separate intercept and amplitude at each frame."""
    doses, y = training.index.to_numpy(), training.to_numpy()

    def occupancy(x, midpoint, slope):
        a = np.power(x / midpoint, slope)
        return a / (1 + a)

    def curves(p):
        h = occupancy(doses, *p)
        design = np.column_stack((np.ones_like(h), h))
        coeff = np.linalg.lstsq(design, y, rcond=None)[0]
        return design @ coeff, coeff

    fit = least_squares(lambda p: (curves(p)[0] - y).ravel(), x0=[np.median(doses), 1.0],
                        bounds=([0.1, 0.25], [100, 8]))
    if not fit.success:
        raise ValueError(fit.message)
    intercept, amplitude = curves(fit.x)[1]
    return intercept + occupancy(10, *fit.x) * amplitude, fit.x


def forecast(observed, simulated, metric):
    for held in (1, 2, 3):
        # Split before estimating curves. The entire test plate and dose are unavailable to every fit.
        train = observed[(observed.dose_nM != 10) & (observed.replicate != held)]
        means = train.pivot_table(index="dose_nM", columns=TIMES, values=metric)
        truth = observed[(observed.dose_nM == 10) & (observed.replicate == held)].set_index(TIMES)[metric]
        if means.isna().any().any() or not truth.sort_index().index.equals(means.columns):
            raise ValueError("Incomplete transfer data on the comparison frames")
        w = np.log(10 / 5) / np.log(30 / 5)
        predictions = {"log-dose interpolation": (1-w)*means.loc[5] + w*means.loc[30]}
        if metric in ("relative_population", "sg2_fraction"):
            predictions["Hill"], (midpoint, slope) = hill(means)
        if simulated is not None:
            paired = simulated[simulated.replicate == held].pivot(index="dose_nM", columns=TIMES, values=metric)
            paired = paired.loc[[0, 10], means.columns]
            if paired.isna().any().any():
                raise ValueError("Missing paired predictions")
            predictions["PhysiCell"] = paired.loc[10]
            # This is a separate hybrid predictor. The paired simulator difference is left unchanged.
            predictions["vehicle + simulated effect"] = means.loc[0] + paired.loc[10] - paired.loc[0]
        for model, predicted in predictions.items():
            frame = pd.DataFrame({"observed": truth, "predicted": predicted}, index=means.columns)
            frame["error"] = (frame.predicted-frame.observed).abs() * (1 if metric == "relative_population" else 100)
            frame["invalid"] = (frame.predicted < 0) | ((metric != "relative_population") & (frame.predicted > 1))
            if model == "Hill":
                frame["midpoint_nM"], frame["slope"] = midpoint, slope
            yield frame.reset_index().assign(replicate=held, dose_nM=10, metric=metric, model=model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="Output directory from compare.py")
    args = parser.parse_args()
    source = args.comparison
    observed = pd.read_csv(source / "population.csv").query("minutes_since_dosing <= 5700")
    minutes = pd.Index(sorted(observed[TIMES].unique()), name=TIMES)
    tracks = pd.concat(incidence(pd.read_csv(source / "lineages.csv"), minutes))
    predicted = events = None
    if (source / "predicted.csv").is_file():
        predicted = pd.read_csv(source / "predicted.csv")
        events = pd.concat(incidence(pd.read_csv(source / "predicted-lineages.csv"), minutes))
    curves = pd.concat([*forecast(observed, predicted, "relative_population"),
                        *forecast(observed, predicted, "sg2_fraction"),
                        *forecast(tracks, events, "division"), *forecast(tracks, events, "death")])
    curves.to_csv(source / "transfer.csv", index=False)
    by = ["metric", "model", "replicate"]
    summary = curves.groupby(by).agg(mae=("error", "mean"), frames=("error", "size"),
                                     invalid=("invalid", "sum"), observed_95h=("observed", "last"),
                                     predicted_95h=("predicted", "last"))
    summary.to_csv(source / "transfer-errors.csv")
    print(summary.groupby(["metric", "model"])[["mae", "invalid"]].mean().round(4))


if __name__ == "__main__":
    main()
