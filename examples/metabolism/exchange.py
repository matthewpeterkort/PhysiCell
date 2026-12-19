"""Compare net glucose and lactate exchange in untreated human HCT116 cultures.

Run with Python alone for the measurement comparisons. Pass --simulate to
check the reference rates and the 11-day forecast with an installed backend.
Sources, normalization and limitations are in README.md.
"""

import argparse
import csv
from dataclasses import dataclass
from math import exp, isclose, log
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Flux:
    """Estimated exchange in fmol/cell/hour, Grassian et al. Tables S1 and S3."""

    glucose: float
    lactate: float

    @property
    def yield_ratio(self) -> float:
        return self.lactate / self.glucose


NORMOXIA = Flux(302.20, 498.60)
HYPOXIA = Flux(752.40, 1416.00)
HALF_SATURATION = 0.092  # mM, transferred from Mao et al. Fig. 2B
REFERENCE_GLUCOSE = 17.5  # mM, tracer medium in Grassian et al.
MG_DL_PER_MILLIMOLAR = 18.0156  # glucose molecular weight of 180.156 g/mol
MINUTES_PER_DAY = 1440


@dataclass(frozen=True)
class Culture:
    """Tidwell et al. Tables 50 and 49, two samples per time point."""

    glucose_mg_dl: tuple[tuple[float, float], ...]  # days 0, 2, 4
    lactate_millimolar: tuple[tuple[float, float], ...]  # days 0, 4

    @property
    def glucose(self):
        return tuple(mean(samples) / MG_DL_PER_MILLIMOLAR for samples in self.glucose_mg_dl)

    @property
    def glucose_loss(self):
        return self.glucose[0] - self.glucose[-1]

    @property
    def lactate_gain(self):
        return mean(self.lactate_millimolar[-1]) - mean(self.lactate_millimolar[0])


MONOLAYER = Culture(
    ((75, 75), (20, 20), (20, 20)),
    ((0.314631, 0.323263), (1.077687, 1.135520)),
)
SPHEROID = Culture(
    ((61, 62), (28, 36), (20, 25)),
    ((0.356495, 0.425119), (0.884765, 0.936556)),
)
MONOLAYER_YIELD = MONOLAYER.lactate_gain / MONOLAYER.glucose_loss

# Blondeel et al. Fig. 3b, digitized concentrations and visible SD bars (mM).
# The underlying workbook reports light intensity with separate calibration curves.
# Missing error bars are unknown, not zero.
BLONDEEL = (
    # Day, glucose, lactate, glucose SD, lactate SD
    (0, 25.35, 2.100, None, None),
    (2, 19.35, 2.775, 0.875, None),
    (4, 16.775, 4.525, 0.775, None),
    (6, 16.525, 7.875, None, 1.45),
    (11, 13.85, 20.125, 2.0, 1.475),
)


def _load_barnes():
    rows = []
    with Path(__file__).with_name("barnes_2020_hct116_rates.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows.append({
                "condition": f"{row['lactic_acid_mM']} mM lactic acid",
                "lactic_acid_mM": float(row["lactic_acid_mM"]),
                "extracellular_pH": float(row["extracellular_pH"]) if row["extracellular_pH"] else None,
                "glucose": float(row["glucose_uptake_fmol_cell_h"]),
                "glucose_sem": float(row["glucose_uptake_sem"]),
                "lactate": float(row["lactate_release_fmol_cell_h"]),
                "lactate_sem": float(row["lactate_release_sem"]),
                "notes": row["notes"],
            })
    return {row["lactic_acid_mM"]: row for row in rows}


BARNES = _load_barnes()
BARNES_BASELINE = Flux(BARNES[0.0]["glucose"], BARNES[0.0]["lactate"])
BARNES_LACTIC_ACID = Flux(BARNES[10.0]["glucose"], BARNES[10.0]["lactate"])
GAGLIO_LACTATE_PER_GLUCOSE = 1.0348 / 0.5239


def depletion(initial, remaining):
    """Integrated Michaelis–Menten demand in mM for a closed volume."""
    return initial - remaining + HALF_SATURATION * log(initial / remaining)


def forecast_glucose(initial, day_two, day):
    """Fit demand on the first two days, then hold it fixed. Solve in log space."""
    demand = depletion(initial, day_two) * day / 2
    lower, upper = -demand / HALF_SATURATION, 0.0
    for _ in range(60):
        fraction_log = (lower + upper) / 2
        remaining = initial * exp(fraction_log)
        if initial - remaining - HALF_SATURATION * fraction_log > demand:
            lower = fraction_log
        else:
            upper = fraction_log
    return remaining


def late_balance():
    """Bound glucose-derived lactate between days 4 and 11 using the plotted means."""
    _, g4, l4, _, _ = BLONDEEL[2]
    _, g11, l11, _, _ = BLONDEEL[-1]
    # One glucose has enough carbon for at most two lactates. With only water
    # loss, the amount V * (2G + L) still cannot increase in this model.
    maximum_gain = 2 * (g4 - g11)
    minimum_water_loss = 1 - (2 * g4 + l4) / (2 * g11 + l11)
    return l11 - l4, maximum_gain, minimum_water_loss


@dataclass(frozen=True)
class Comparison:
    study: str
    condition: str
    quantity: str
    predicted: float
    observed: float
    units: str = "mM"
    sd: float | None = None


def comparisons():
    """Apply each calibration to data excluded from its fit."""
    for name, ratio in [("Tidwell 2D", MONOLAYER_YIELD), ("Grassian 21%", NORMOXIA.yield_ratio)]:
        yield Comparison("Tidwell", f"3D, measured glucose, {name} yield", "lactate gain",
                         ratio * SPHEROID.glucose_loss, SPHEROID.lactate_gain)
    start, middle, end = SPHEROID.glucose
    day_four = forecast_glucose(start, middle, 4)
    yield Comparison("Tidwell", "3D, first 2 days fit", "day 4 glucose", day_four, end)
    yield Comparison("Tidwell", "3D, first 2 days fit", "lactate gain",
                     MONOLAYER_YIELD * (start - day_four), SPHEROID.lactate_gain)
    yield Comparison("Grassian", "2% oxygen, 21% yield", "lactate release",
                     NORMOXIA.yield_ratio * HYPOXIA.glucose, HYPOXIA.lactate, "fmol/cell/h")

    # Independent HCT116 control flux estimates, Gaglio et al. Additional file 2, H53 and H55.
    yield Comparison("Gaglio", "HCT116 control, Grassian 21% yield", "lactate per glucose",
                     NORMOXIA.yield_ratio, GAGLIO_LACTATE_PER_GLUCOSE, "mol/mol")

    # Barnes et al. 2020 Fig. 3a-b, HCT116 vehicle, 5.6 mM glucose / 2 mM
    # glutamine / 10% FBS, 24 h, rates in fmol/cell/h. The 10 mM lactic acid
    # condition is separated because exogenous lactate can be oxidized despite
    # net release; it is not a lactate-yield test.
    for ratio_name, ratio in [("Grassian 21%", NORMOXIA.yield_ratio),
                               ("Gaglio HCT116 control", GAGLIO_LACTATE_PER_GLUCOSE)]:
        yield Comparison("Barnes", f"HCT116 untreated, measured glucose, {ratio_name} yield",
                         "lactate release", ratio * BARNES_BASELINE.glucose,
                         BARNES_BASELINE.lactate, "fmol/cell/h")
        yield Comparison("Barnes", f"HCT116 untreated, {ratio_name} yield", "lactate per glucose",
                         ratio, BARNES_BASELINE.yield_ratio, "mol/mol")
    yield Comparison("Barnes", "HCT116 10 mM lactic acid pH 6.8, net release",
                     "lactate release", BARNES_BASELINE.lactate, BARNES_LACTIC_ACID.lactate,
                     "fmol/cell/h")
    yield Comparison("Barnes", "HCT116 10 mM lactic acid pH 6.8, net uptake",
                     "glucose uptake", BARNES_BASELINE.glucose, BARNES_LACTIC_ACID.glucose,
                     "fmol/cell/h")

    # Saoub et al. Fig. 5C, approximate wild-type 24 h means in mM.
    # Subtract the 21% condition to cancel the unknown initial lactate.
    normal_glucose, normal_lactate = 5.6, 8.5
    for oxygen, glucose, lactate in [(1, 2.7, 16.0), (0.1, 3.2, 15.3)]:
        observed = lactate - normal_lactate
        constant = NORMOXIA.yield_ratio * (normal_glucose - glucose)
        yield Comparison("Saoub", f"{oxygen}% vs 21%, constant yield", "lactate difference", constant, observed)
        for initial in (10.0, 11.1):
            adapted = HYPOXIA.yield_ratio * (initial - glucose) - NORMOXIA.yield_ratio * (initial - normal_glucose)
            condition = f"{oxygen}% vs 21%, adapted yield, start {initial} mM"
            yield Comparison("Saoub", condition, "lactate difference", adapted, observed)

    _, initial_glucose, initial_lactate, _, _ = BLONDEEL[0]
    for day, glucose, lactate, glucose_sd, lactate_sd in BLONDEEL[1:]:
        for name, ratio in [("Tidwell 2D", MONOLAYER_YIELD), ("Grassian 21%", NORMOXIA.yield_ratio)]:
            predicted = initial_lactate + ratio * (initial_glucose - glucose)
            yield Comparison("Blondeel", f"day {day}, measured glucose, {name} yield",
                             "lactate", predicted, lactate, sd=lactate_sd)
        if day > 2:
            forecast = forecast_glucose(initial_glucose, BLONDEEL[1][1], day)
            yield Comparison("Blondeel", f"day {day}, first 2 days fit", "glucose", forecast, glucose,
                             sd=glucose_sd)
            yield Comparison("Blondeel", f"day {day}, first 2 days fit, Tidwell 2D yield", "lactate",
                             initial_lactate + MONOLAYER_YIELD * (initial_glucose - forecast), lactate,
                             sd=lactate_sd)
    observed, maximum, _ = late_balance()
    yield Comparison("Blondeel", "days 4 to 11, fixed volume, glucose-only ceiling", "lactate gain",
                     maximum, observed)


def flux_model(*, hypoxic):
    """A single diffusion step with a pre-adapted cell, at the two reference conditions."""
    from physicell import Glycolysis, HypoxiaResponse, Metabolism, MichaelisMenten, Model, Substrate

    baseline = Model.from_yaml(Path(__file__).with_name("model.yaml"))
    oxygen = 0.02 if hypoxic else 0.2
    model = Model(settings=baseline.settings, substrates=[
        Substrate(name="glucose", units="mM", initial_concentration=REFERENCE_GLUCOSE),
        Substrate(name="oxygen", units="mM", initial_concentration=oxygen),
        Substrate(name="lactate", units="mM"),
    ])
    model.duration = 0
    tumor = model.get_cell_type("HCT116")
    _, oxygen_uptake = tumor.phenotype.metabolism.uptake
    # Treat the population-average flux as the rate at the reference concentration.
    maximum = NORMOXIA.glucose / 60 * (1 + HALF_SATURATION / REFERENCE_GLUCOSE)
    glucose = MichaelisMenten(substrate="glucose", max_rate=maximum, half_saturation=HALF_SATURATION)
    tumor.configure(
        metabolism=Metabolism(
            uptake=[glucose, oxygen_uptake],
            glycolysis=Glycolysis(
                lactate_per_glucose=NORMOXIA.yield_ratio,
                hypoxic_uptake_factor=HYPOXIA.glucose / NORMOXIA.glucose,
                hypoxic_lactate_per_glucose=HYPOXIA.yield_ratio,
            ),
        ),
        adaptation=HypoxiaResponse(oxygen="oxygen", threshold=0.05, induction_time=60,
                                   recovery_time=60, initial=float(hypoxic)),
    )
    return model


def forecast_model(step_minutes):
    """Represent the culture's fitted demand per volume by one cell in a 2 nL voxel."""
    from physicell import Glycolysis, Metabolism, MichaelisMenten, Model, Substrate, TimeSettings

    _, glucose, lactate, _, _ = BLONDEEL[0]
    demand_per_minute = depletion(glucose, BLONDEEL[1][1]) / (2 * MINUTES_PER_DAY)
    model = Model(
        settings=Model.from_yaml(Path(__file__).with_name("model.yaml")).settings,
        time=TimeSettings(duration=BLONDEEL[-1][0] * MINUTES_PER_DAY - step_minutes,
                          dt_diffusion=step_minutes, dt_mechanics=60, dt_phenotype=60),
        substrates=[
            Substrate(name="glucose", units="mM", initial_concentration=glucose),
            Substrate(name="lactate", units="mM", initial_concentration=lactate),
        ],
    )
    model.settings["save"]["full_data"]["interval"] = MINUTES_PER_DAY
    # One mM in this voxel is 2,000 fmol. The assay constrains aggregate
    # demand per volume, not the independent cell count and per-cell uptake.
    model.get_cell_type("HCT116").configure(metabolism=Metabolism(
        uptake=[MichaelisMenten(substrate="glucose", max_rate=2000 * demand_per_minute,
                                half_saturation=HALF_SATURATION)],
        glycolysis=Glycolysis(lactate_per_glucose=MONOLAYER_YIELD),
    ))
    return model


def verify_engine(directory):
    from physicell import Snapshot

    for hypoxic, reference in [(False, NORMOXIA), (True, HYPOXIA)]:
        name = "hypoxia" if hypoxic else "normoxia"
        run = flux_model(hypoxic=hypoxic).simulate(output_dir=directory / name, snapshots=True)
        final = run.final_snapshot
        for column, expected in [("metabolic_uptake_glucose", reference.glucose),
                                 ("metabolic_release_lactate", reference.lactate)]:
            actual = float(final.cell_column(column)[0]) * 60
            if not isclose(actual, expected, rel_tol=1e-5):
                raise AssertionError(f"{name} {column} was {actual}, expected {expected} fmol/cell/h")
            print(f"{name} {column} = {actual:.2f} fmol/cell/h")

    run = forecast_model(15).simulate(output_dir=directory / "forecast", snapshots=True)
    frames = {s.simulation_time: s for s in map(Snapshot, run.snapshots)}
    _, initial, baseline, _, _ = BLONDEEL[0]
    for day, glucose, lactate, _, _ in BLONDEEL[1:]:
        frame = frames[day * MINUTES_PER_DAY]
        expected = forecast_glucose(initial, BLONDEEL[1][1], day)
        for field, reference, measured in [("glucose", expected, glucose),
                                           ("lactate", baseline + MONOLAYER_YIELD * (initial - expected), lactate)]:
            actual = float(frame.substrate(field)[0])
            if not isclose(actual, reference, abs_tol=0.001):
                raise AssertionError(f"day {day} {field} was {actual} mM, exact solution {reference} mM")
            print(f"day {day} {field} = {actual:.3f} mM, experiment ≈ {measured:.3f} mM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/metabolism/exchange.csv"))
    parser.add_argument("--simulate", action="store_true", help="verify rates and the 11-day forecast in PhysiCell")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("study", "condition", "quantity", "units", "predicted", "reference", "error", "sd"))
        for row in comparisons():
            writer.writerow((row.study, row.condition, row.quantity, row.units, row.predicted, row.observed,
                             row.predicted - row.observed, row.sd))
    observed, maximum, water_loss = late_balance()
    print(f"Days 4–11 at fixed volume: {observed:.2f} mM lactate gain, at most {maximum:.2f} mM "
          f"from concurrent glucose loss. Explaining the excess by water loss alone requires ≥{water_loss:.1%}.")
    if args.simulate:
        verify_engine(args.output.with_suffix(""))


if __name__ == "__main__":
    main()
