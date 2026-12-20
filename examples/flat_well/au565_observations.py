"""Convert the published AU565 gemcitabine time series to long-form observations."""

import argparse
import csv
import math
from pathlib import Path


def read_series(path, trial_columns):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["time", *trial_columns]:
            raise ValueError(f"{path}: unexpected time or trial columns")
        series = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: incomplete or extra columns at line {reader.line_num}")
            time = float(row["time"])
            if not math.isfinite(time) or time < 0 or (series and time <= next(reversed(series))):
                raise ValueError(f"{path}: times must be finite, nonnegative, and strictly increasing")
            series[time] = [None if row[column] == "" else float(row[column]) for column in trial_columns]
        if not series:
            raise ValueError(f"{path}: no observations")
        return series


def observations(source):
    """Yield published dose, replicate, time, and phase measurements."""
    with (source / "concentrations.csv").open(newline="", encoding="utf-8-sig") as stream:
        dose_rows = [row[1:] for row in csv.reader(stream) if row and row[0].strip().lower() == "gemcitabine"]
    if len(dose_rows) != 1:
        raise ValueError("Expected one gemcitabine concentration row")
    doses = [float(value) for value in dose_rows[0]]
    if (not doses or doses[0] != 0 or len(set(doses)) != len(doses)
            or any(not math.isfinite(dose) or dose < 0 for dose in doses)):
        raise ValueError("Expected distinct nonnegative doses starting with the zero-dose control")
    trials = [f"trial{index}" for index in range(1, len(doses) + 1)]
    for replicate in range(1, 4):
        phase = read_series(source / f"Gemcitabine{replicate}.csv", trials)
        population = read_series(source / f"Gemcitabine{replicate}_pop.csv", trials)
        if phase.keys() != population.keys():
            raise ValueError(f"Replicate {replicate}: phase and population observation times differ")
        for time, fractions in phase.items():
            for dose, percent, relative in zip(doses, fractions, population[time], strict=True):
                if percent is not None and not 0 <= percent <= 100:
                    raise ValueError(f"Replicate {replicate}: S/G2 percentage out of range at {time:g} h")
                if relative is not None and (not math.isfinite(relative) or relative < 0):
                    raise ValueError(f"Replicate {replicate}: invalid relative population at {time:g} h")
                sg2 = percent / 100 if percent is not None else None
                g1_population = relative * (1 - sg2) if relative is not None and sg2 is not None else None
                sg2_population = relative * sg2 if relative is not None and sg2 is not None else None
                yield replicate, dose, time * 60, relative, sg2, g1_population, sg2_population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the authors' data/AU565_round1 directory")
    parser.add_argument("output", type=Path, help="Output observation CSV")
    args = parser.parse_args()
    try:
        rows = list(observations(args.source))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("replicate", "dose_nM", "minutes_since_dosing", "relative_population",
                         "sg2_fraction", "relative_g1_population", "relative_sg2_population"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
