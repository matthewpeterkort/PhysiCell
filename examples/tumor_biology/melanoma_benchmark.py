"""Freeze and run the human melanoma spheroid spatial benchmark.

Data: Murphy et al., PLoS Comput Biol 19(1): e1010833 (2023), published
workbooks at github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation
(commit 4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4). The primary benchmark uses
WM983b normoxia for calibration and WM983b hypoxia as the held-out condition.
Oxygen switches are reserved for adaptation. The reduced spatial model follows
Greenspan's radius equations with oxygen diffusion/consumption and a separately
fit inhibited-region scale (Murphy et al., Eqs. 1-3 and 6.1-6.3).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MEASUREMENTS = Path(__file__).with_name("melanoma_measurements.csv")
DEFAULT_OUTPUT = ROOT / "output/tumor-biology/melanoma"
SOURCE_REPOSITORY = "https://github.com/ryanmurphy42/Murphy2022SpheroidOxygenAdaptation"
SOURCE_COMMIT = "4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4"
SOURCE_DOI = "10.1371/journal.pcbi.1010833"
SHEET = "Sheet1"
WORKBOOKS = {
    "WM983": "ExpOA_WM983b.xlsx",
    "WM793": "ExpOA_WM793b.xlsx",
    "WM164": "ExpOA_WM164.xlsx",
}

READOUTS = ("outer", "inhibited", "necrotic", "hypoxic")
READOUT_COLUMNS = {
    "outer": "outer_radius_um",
    "inhibited": "inhibited_radius_um",
    "necrotic": "necrotic_radius_um",
    "hypoxic": "hypoxic_radius_um",
}
SOURCE_COLUMNS = {
    "outer": "OuterRadius",
    "inhibited": "InhibitedRadius",
    "necrotic": "NecroticRadius",
    "hypoxic": "PIMOuterRadius",
}

# Condition codes map to endpoint days in the published workbooks.
SCENARIOS = {
    "normoxia": {2: 17, 3: 18, 4: 19, 6: 15, 8: 16},
    "hypoxia": {2: 1, 4: 2, 6: 3, 8: 4},
    "deoxygenation": {2: 17, 3: 11, 4: 12, 6: 13, 8: 14},
    "reoxygenation_day2": {2: 1, 3: 5, 4: 6, 6: 7, 8: 8},
    "reoxygenation_day4": {2: 1, 4: 2, 6: 9, 8: 10},
}

CALIBRATION = ("WM983", "normoxia")
HELD_OUT = ("WM983", "hypoxia")
RESERVED_ADAPTATION = (
    ("WM983", "deoxygenation"),
    ("WM793", "reoxygenation_day2"),
    ("WM793", "reoxygenation_day4"),
    ("WM164", "reoxygenation_day2"),
    ("WM164", "reoxygenation_day4"),
)

ASSAY = {
    "cell_line": "WM983b (human metastatic melanoma, FUCCI-transduced)",
    "medium": "Tu4% medium, 200 uL per well; 50% medium replaced on days 3 and 7",
    "geometry": "single spheroid per 96-well agarose-coated well, 5000 cells seeded",
    "normoxia": "37 C, 5% CO2, ambient 21% O2",
    "hypoxia": "37 C, 5% CO2, 2% O2",
    "endpoint_days": [2, 3, 4, 6, 8],
    "imaging": "confocal equatorial plane, area converted to equivalent radius sqrt(A/pi)",
    "inhibited_boundary": "radial position where 20% of cells are cycling",
    "hypoxic_measurement": "pimonidazole staining; hypoxic threshold 1.32% O2",
    "observation": "independent endpoint spheroids; not a longitudinal series",
}

MODEL_CONSTANTS = {
    "oxygen_diffusivity_um2_per_day": 2e-9 * 1e12 * 86400.0,
    "normoxia_o2_percent": 21.0,
    "hypoxia_o2_percent": 2.0,
    "necrotic_o2_threshold_percent": 0.0,
    "hypoxic_o2_threshold_percent": 1.32,
    "day_origin": 2,
    "simulation_step_days": 0.05,
}

TRANSFER = {
    "primary_held_out_initial_radius": "condition-specific mean outer radius on day 2",
    "normoxia_to_hypoxia": (
        "fixed oxygen consumption and waste parameters: Rc scales as sqrt(p_inf), "
        "Rd, s and lambda stay fixed"
    ),
    "reserved_switches": "not used for calibration or held-out scoring",
}

WEIGHTS = {
    "within_readout": "each non-missing spheroid row has equal weight",
    "across_readouts": "each readout contributes equal weight to the aggregate loss",
    "missing_values": "paired exclusion per readout; zero radii are measured absences",
}

TOLERANCE_DEFINITION = (
    "median across calibration days of the within-day biological standard deviation "
    "(sample SD, ddof=1) in micrometers"
)


def extract_measurements(source_directory: Path, destination: Path) -> None:
    """Convert the three published workbooks' kept rows to one normalized CSV."""
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rows = []
    for cell_line, filename in WORKBOOKS.items():
        path = source_directory / filename
        with zipfile.ZipFile(path) as archive:
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                for item in root.findall(namespace + "si"):
                    shared.append("".join(node.text or "" for node in item.iter(namespace + "t")))
            root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
            parsed = []
            for row in root.findall(".//" + namespace + "sheetData/" + namespace + "row"):
                cells = {}
                for cell in row.findall(namespace + "c"):
                    column = "".join(ch for ch in cell.get("r") if ch.isalpha())
                    value = cell.find(namespace + "v")
                    text = value.text if value is not None else ""
                    if cell.get("t") == "s":
                        text = shared[int(text)]
                    cells[column] = text
                parsed.append(cells)
        header = parsed[0]
        for cells in parsed[1:]:
            record = {header[key]: cells.get(key, "") for key in header}
            if record.get("CellLine") != cell_line or record.get("Keep") != "1":
                continue
            row = {
                "cell_line": cell_line,
                "workbook": filename,
                "sheet": SHEET,
                "fname": record["fname"],
                "condition": int(float(record["Condition"])),
                "replicate": int(float(record["Replicate"])),
                "day": int(float(record["Day"])),
            }
            for readout in READOUTS:
                text = record.get(SOURCE_COLUMNS[readout], "")
                row[READOUT_COLUMNS[readout]] = "" if text.strip() == "" else float(text)
            rows.append(row)
    rows.sort(key=lambda item: (item["cell_line"], item["day"], item["condition"], item["fname"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["cell_line", "workbook", "sheet", "fname", "condition", "day", "replicate",
                  *[READOUT_COLUMNS[name] for name in READOUTS]]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_measurements(path: Path = MEASUREMENTS) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = {
                "cell_line": raw["cell_line"],
                "workbook": raw["workbook"],
                "sheet": raw["sheet"],
                "fname": raw["fname"],
                "condition": int(raw["condition"]),
                "day": int(raw["day"]),
                "replicate": int(raw["replicate"]),
            }
            for readout in READOUTS:
                text = raw[READOUT_COLUMNS[readout]].strip()
                row[readout] = None if text == "" else float(text)
            rows.append(row)
    return rows


def scenario_rows(rows: list[dict], cell_line: str, scenario: str) -> list[dict]:
    mapping = {day: condition for day, condition in SCENARIOS[scenario].items()}
    selected = []
    for row in rows:
        if row["cell_line"] != cell_line:
            continue
        if mapping.get(row["day"]) == row["condition"]:
            selected.append(row)
    return selected


def summarize(rows: list[dict]) -> dict:
    summary = {"n_spheroids": len({row["fname"] for row in rows}), "readouts": {}}
    for readout in READOUTS:
        by_day = defaultdict(list)
        for row in rows:
            if row[readout] is not None:
                by_day[row["day"]].append(row[readout])
        summary["readouts"][readout] = {
            str(day): {
                "n": len(values),
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else None,
            }
            for day, values in sorted(by_day.items())
        }
    return summary


def mean_readout_tolerance(rows: list[dict]) -> float:
    values = []
    for readout in READOUTS:
        by_day = defaultdict(list)
        for row in rows:
            if row[readout] is not None:
                by_day[row["day"]].append(row[readout])
        sds = [statistics.stdev(items) for items in by_day.values() if len(items) > 1]
        values.append(statistics.median(sds))
    return statistics.mean(values)


def readout_tolerances(rows: list[dict]) -> dict[str, float]:
    tolerances = {}
    for readout in READOUTS:
        by_day = defaultdict(list)
        for row in rows:
            if row[readout] is not None:
                by_day[row["day"]].append(row[readout])
        sds = [statistics.stdev(items) for items in by_day.values() if len(items) > 1]
        tolerances[readout] = statistics.median(sds)
    return tolerances


def data_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(rows: list[dict], measurements_path: Path = MEASUREMENTS) -> dict:
    calibration = scenario_rows(rows, *CALIBRATION)
    held_out = scenario_rows(rows, *HELD_OUT)
    reserved = {
        f"{cell_line}:{scenario}": summarize(scenario_rows(rows, cell_line, scenario))
        for cell_line, scenario in RESERVED_ADAPTATION
    }
    calibration_day2 = [row["outer"] for row in calibration if row["day"] == 2 and row["outer"] is not None]
    held_out_day2 = [row["outer"] for row in held_out if row["day"] == 2 and row["outer"] is not None]
    return {
        "source": {
            "citation": "Murphy et al., PLoS Comput Biol 19(1): e1010833 (2023)",
            "doi": SOURCE_DOI,
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "workbooks": list(WORKBOOKS.values()),
            "sheet": SHEET,
            "rows_in_csv": len(rows),
        },
        "assay": ASSAY,
        "data_sha256": data_sha256(measurements_path),
        "splits": {
            "calibration": {"cell_line": CALIBRATION[0], "scenario": CALIBRATION[1],
                            "conditions": SCENARIOS[CALIBRATION[1]], **summarize(calibration)},
            "held_out": {"cell_line": HELD_OUT[0], "scenario": HELD_OUT[1],
                         "conditions": SCENARIOS[HELD_OUT[1]], **summarize(held_out)},
            "reserved_adaptation": reserved,
        },
        "readouts": {
            name: {
                "source_column": SOURCE_COLUMNS[name],
                "units": "um",
                "zero": "measured absence of that region",
                "missing": "excluded pairwise for that readout only",
            }
            for name in READOUTS
        },
        "weights": WEIGHTS,
        "tolerances_um": {
            "definition": TOLERANCE_DEFINITION,
            "calibration_median_within_day_sd": readout_tolerances(calibration),
            "mean_readout_tolerance_um": mean_readout_tolerance(calibration),
        },
        "initial_conditions": {
            "calibration_day2_mean_outer_um": statistics.mean(calibration_day2),
            "held_out_day2_mean_outer_um": statistics.mean(held_out_day2),
            "role": "measured day-2 outer radius fixes the t=0 initial radius for each condition",
        },
        "baseline": {
            "name": "homogeneous exponential outer-radius growth",
            "equation": "Ro(t) = Ro0 * exp(s_h * t / 3)",
            "fitted_parameters": ["s_h"],
            "internal_readouts": "predicted as zero because there are no spatial gradients",
        },
        "model": {
            "name": "spatial oxygen/waste-inhibited Greenspan radius model",
            "fitted_parameters": ["s", "lambda", "Rc", "Rd"],
            "fixed": MODEL_CONSTANTS,
            "equations": [
                "dRo/dt = (1/Ro^2) * ((s/3)*(Ro^3 - max(Rn,Ri)^3) - lambda*Rn^3)",
                "p(r) = p_inf*(1 - (Ro^2-r^2)/Rc^2 + 2*Rn^3*(1/r - 1/Ro)/Rc^2)",
                "waste boundary Rd^2 = Ro^2 - Ri^2 - 2*Rn^3*(1/Ri - 1/Ro)",
            ],
        },
        "transfer": TRANSFER,
    }


def necrotic_radius(outer: float, critical: float) -> float:
    if outer <= 0 or critical <= 0 or outer <= critical:
        return 0.0
    rho = critical / outer
    target = rho * rho
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = 0.5 * (low + high)
        value = 1.0 - 3.0 * middle * middle + 2.0 * middle ** 3
        if value > target:
            low = middle
        else:
            high = middle
    return outer * 0.5 * (low + high)


def inhibited_radius(outer: float, necrotic: float, critical: float, scale: float) -> float:
    if outer <= 0 or scale <= 0:
        return 0.0
    if necrotic >= outer:
        return 0.0
    if necrotic > 0:
        available = outer * outer - necrotic * necrotic - 2.0 * necrotic ** 3 * (1.0 / necrotic - 1.0 / outer)
    else:
        available = outer * outer
    target = scale * scale
    if target > available * (1.0 + 1e-12):
        return 0.0
    low, high = necrotic, outer
    for _ in range(24):
        middle = 0.5 * (low + high)
        if middle > 0:
            value = outer * outer - middle * middle - 2.0 * necrotic ** 3 * (1.0 / middle - 1.0 / outer)
        else:
            value = available
        if value > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def hypoxic_radius(outer: float, necrotic: float, critical: float, partial_pressure: float) -> float:
    threshold = MODEL_CONSTANTS["hypoxic_o2_threshold_percent"]
    if outer <= 0 or critical <= 0 or partial_pressure <= threshold:
        return 0.0
    if necrotic > 0:
        inner = necrotic
        inner_value = 0.0
    else:
        inner = 0.0
        inner_value = partial_pressure * (1.0 - (outer / critical) ** 2)
    if inner_value >= threshold:
        return 0.0
    low, high = inner, outer
    for _ in range(24):
        middle = 0.5 * (low + high)
        if middle <= 0:
            value = inner_value
        else:
            value = partial_pressure * (
                1.0 - (outer * outer - middle * middle) / (critical * critical)
                + 2.0 * necrotic ** 3 * (1.0 / middle - 1.0 / outer) / (critical * critical)
            )
        if value < threshold:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def radii_at(outer: float, partial_pressure: float, critical: float, waste_scale: float):
    necrotic = necrotic_radius(outer, critical)
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    hypoxic = hypoxic_radius(outer, necrotic, critical, partial_pressure)
    return outer, necrotic, inhibited, hypoxic


def derivative(outer: float, growth: float, loss: float, critical: float, waste_scale: float) -> float:
    if outer <= 0:
        return 0.0
    necrotic = necrotic_radius(outer, critical)
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    removed = max(necrotic, inhibited) ** 3
    return (growth / 3.0 * (outer ** 3 - removed) - loss * necrotic ** 3) / (outer * outer)


def simulate_spatial(growth: float, loss: float, critical: float, waste_scale: float,
                     initial_outer: float, partial_pressure: float, days: list[int]) -> dict:
    target_days = sorted(set(days))
    step = MODEL_CONSTANTS["simulation_step_days"]
    max_day = max(target_days)
    steps = int(round(max_day / step))
    target_steps = {int(round(day / step)): day for day in target_days}
    outer = initial_outer
    result = {}

    def record(day: int) -> None:
        ro, rn, ri, rp = radii_at(outer, partial_pressure, critical, waste_scale)
        result[day] = {"outer": ro, "necrotic": rn, "inhibited": ri, "hypoxic": rp}

    if 0 in target_days:
        record(0)
    for index in range(1, steps + 1):
        k1 = derivative(outer, growth, loss, critical, waste_scale)
        k2 = derivative(outer + 0.5 * step * k1, growth, loss, critical, waste_scale)
        k3 = derivative(outer + 0.5 * step * k2, growth, loss, critical, waste_scale)
        k4 = derivative(outer + step * k3, growth, loss, critical, waste_scale)
        outer = max(1e-9, outer + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)
        if index in target_steps:
            record(target_steps[index])
    return result


def dataset_weights(rows: list[dict]) -> dict[str, float]:
    counts = {readout: sum(row[readout] is not None for row in rows) for readout in READOUTS}
    return {readout: 1.0 / (len(READOUTS) * counts[readout]) for readout in READOUTS if counts[readout]}


def residual_list(rows: list[dict], predictions: dict, readout: str) -> list[tuple[int, float, float]]:
    residual = []
    for row in rows:
        observed = row[readout]
        if observed is None:
            continue
        predicted = predictions[row["day"] - MODEL_CONSTANTS["day_origin"]][readout]
        residual.append((row["day"], predicted, observed))
    return residual


def loss(rows: list[dict], predictions: dict) -> float:
    weights = dataset_weights(rows)
    total = 0.0
    for readout in READOUTS:
        if readout not in weights:
            continue
        for _, predicted, observed in residual_list(rows, predictions, readout):
            total += weights[readout] * (predicted - observed) ** 2
    return total


def nelder_mead(function, start: np.ndarray, step: float = 0.2, max_iterations: int = 3000,
                tolerance: float = 1e-9):
    dimension = len(start)
    simplex = [np.array(start, dtype=float)]
    for axis in range(dimension):
        point = np.array(start, dtype=float)
        point[axis] += step
        simplex.append(point)
    values = [function(point) for point in simplex]
    for _ in range(max_iterations):
        order = np.argsort(values)
        simplex = [simplex[index] for index in order]
        values = [values[index] for index in order]
        if (np.max(np.abs(np.asarray(simplex[1:]) - simplex[0])) < tolerance
                and abs(values[-1] - values[0]) < tolerance):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        reflected_value = function(reflected)
        if reflected_value < values[0]:
            expanded = centroid + 2.0 * (reflected - centroid)
            expanded_value = function(expanded)
            if expanded_value < reflected_value:
                simplex[-1], values[-1] = expanded, expanded_value
            else:
                simplex[-1], values[-1] = reflected, reflected_value
        elif reflected_value < values[-2]:
            simplex[-1], values[-1] = reflected, reflected_value
        else:
            if reflected_value < values[-1]:
                contracted = centroid + 0.5 * (reflected - centroid)
                bound = reflected_value
            else:
                contracted = centroid + 0.5 * (simplex[-1] - centroid)
                bound = values[-1]
            contracted_value = function(contracted)
            if contracted_value < bound:
                simplex[-1], values[-1] = contracted, contracted_value
            else:
                for index in range(1, dimension + 1):
                    simplex[index] = simplex[0] + 0.5 * (simplex[index] - simplex[0])
                    values[index] = function(simplex[index])
    best = int(np.argmin(values))
    return simplex[best], values[best]


def half_interval(function, low: float, high: float, iterations: int = 120) -> float:
    left, right = low, high
    for _ in range(iterations):
        first = left + (right - left) / 3.0
        second = right - (right - left) / 3.0
        if function(first) < function(second):
            right = second
        else:
            left = first
        if right - left < 1e-10:
            break
    return 0.5 * (left + right)


def fit_homogeneous(rows: list[dict], initial_outer: float) -> tuple[float, dict]:
    outer_rows = [row for row in rows if row["outer"] is not None]
    days = sorted({row["day"] - MODEL_CONSTANTS["day_origin"] for row in outer_rows})

    def evaluate(log_growth: float) -> tuple[float, dict]:
        growth = math.exp(log_growth)
        predictions = {
            day: {"outer": initial_outer * math.exp(growth * day / 3.0),
                  "necrotic": 0.0, "inhibited": 0.0, "hypoxic": 0.0}
            for day in days
        }
        error = sum((predictions[row["day"] - MODEL_CONSTANTS["day_origin"]]["outer"] - row["outer"]) ** 2
                    for row in outer_rows) / len(outer_rows)
        return error, predictions

    low, high = math.log(1e-4), math.log(5.0)
    best = half_interval(lambda value: evaluate(value)[0], low, high)
    error, predictions = evaluate(best)
    return math.exp(best), predictions


def fit_spatial(rows: list[dict], initial_outer: float, partial_pressure: float) -> tuple[dict, dict]:
    days = sorted({row["day"] - MODEL_CONSTANTS["day_origin"] for row in rows})
    day_list = [day for day in days]

    def unpack(log_parameters: np.ndarray):
        growth, necrotic_loss, critical, waste = np.exp(log_parameters)
        return float(growth), float(necrotic_loss), float(critical), float(waste)

    def objective(log_parameters: np.ndarray) -> float:
        if np.any(log_parameters < math.log(1e-4)) or np.any(log_parameters > math.log(2000.0)):
            return 1e12
        growth, necrotic_loss, critical, waste = unpack(log_parameters)
        if growth > 5.0 or necrotic_loss > 5.0:
            return 1e12
        predictions = simulate_spatial(
            growth, necrotic_loss, critical, waste, initial_outer, partial_pressure, day_list
        )
        return loss(rows, predictions)

    starts = (
        (0.2339, 0.4115, 247.48, 228.40),
        (0.05, 0.10, 180.0, 150.0),
        (0.25, 1.00, 250.0, 220.0),
    )
    best, value = None, math.inf
    for start in starts:
        candidate, candidate_value = nelder_mead(
            objective, np.log(np.array(start)), step=0.15, max_iterations=1200, tolerance=1e-7
        )
        if candidate_value < value:
            best, value = candidate, candidate_value
    for _ in range(2):
        restart, restart_value = nelder_mead(
            objective, best, step=0.05, max_iterations=800, tolerance=1e-7
        )
        if restart_value < value:
            best, value = restart, restart_value
        else:
            break
    parameters = unpack(best)
    growth, loss_rate, critical, waste = parameters
    predictions = simulate_spatial(growth, loss_rate, critical, waste, initial_outer, partial_pressure, day_list)
    return {"growth_rate_per_day": growth, "necrotic_loss_per_day": loss_rate,
            "critical_radius_um": critical, "waste_radius_um": waste}, predictions


def metrics(rows: list[dict], predictions: dict) -> dict:
    result = {}
    for readout in READOUTS:
        residuals = residual_list(rows, predictions, readout)
        if not residuals:
            continue
        errors = np.array([predicted - observed for _, predicted, observed in residuals])
        result[readout] = {
            "n": len(errors),
            "bias_um": float(np.mean(errors)),
            "mae_um": float(np.mean(np.abs(errors))),
            "rmse_um": float(np.sqrt(np.mean(errors ** 2))),
        }
    weighted_squared = 0.0
    for readout in READOUTS:
        if readout not in result:
            continue
        result[readout]["weighted_rmse_um"] = result[readout]["rmse_um"]
        weighted_squared += result[readout]["rmse_um"] ** 2 / len(result)
    result["aggregate"] = {"weighted_rmse_um": math.sqrt(weighted_squared),
                           "readout_weight": 1.0 / len([name for name in READOUTS if name in result])}
    return result


def bootstrap_metrics(rows: list[dict], predictions: dict, seed: int = 20260112,
                      draws: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    result = {}
    for readout in READOUTS:
        residual = residual_list(rows, predictions, readout)
        if not residual:
            continue
        strata = defaultdict(list)
        for day, predicted, observed in residual:
            strata[day].append(predicted - observed)
        sample_rmse = []
        sample_bias = []
        for _ in range(draws):
            errors = []
            for day_values in strata.values():
                values = np.asarray(day_values)
                picks = rng.integers(0, len(values), len(values))
                errors.extend(values[picks].tolist())
            array = np.asarray(errors)
            sample_rmse.append(float(np.sqrt(np.mean(array ** 2))))
            sample_bias.append(float(np.mean(array)))
        result[readout] = {
            "bootstrap_draws": draws,
            "bootstrap_seed": seed,
            "method": "stratified resampling of biological replicates within day",
            "rmse_95ci_um": [float(np.percentile(sample_rmse, 2.5)),
                             float(np.percentile(sample_rmse, 97.5))],
            "bias_95ci_um": [float(np.percentile(sample_bias, 2.5)),
                             float(np.percentile(sample_bias, 97.5))],
        }
    return result


def build_predictions(rows: list[dict], spatial: dict, homogeneous: dict, source: str) -> list[dict]:
    output = []
    for row in rows:
        day_index = row["day"] - MODEL_CONSTANTS["day_origin"]
        for readout in READOUTS:
            output.append({
                "split": source,
                "cell_line": row["cell_line"],
                "condition": row["condition"],
                "day": row["day"],
                "replicate": row["replicate"],
                "fname": row["fname"],
                "readout": readout,
                "observed_um": "" if row[readout] is None else row[readout],
                "spatial_um": spatial[day_index][readout],
                "homogeneous_um": homogeneous[day_index][readout],
            })
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_day_summary(rows: list[dict], spatial: dict, homogeneous: dict) -> list[dict]:
    summary = []
    for readout in READOUTS:
        days = sorted({row["day"] for row in rows})
        for day in days:
            values = [row[readout] for row in rows if row["day"] == day and row[readout] is not None]
            if not values:
                continue
            index = day - MODEL_CONSTANTS["day_origin"]
            summary.append({
                "readout": readout,
                "day": day,
                "n": len(values),
                "observed_mean_um": statistics.mean(values),
                "observed_sd_um": statistics.stdev(values) if len(values) > 1 else "",
                "spatial_prediction_um": spatial[index][readout],
                "homogeneous_prediction_um": homogeneous[index][readout],
            })
    return summary


def freeze(manifest: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "freeze.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote frozen benchmark manifest to {path}")


def validate_manifest(manifest: dict, rows: list[dict], measurements_path: Path) -> None:
    if manifest["data_sha256"] != data_sha256(measurements_path):
        raise ValueError("Measurement CSV changed after the benchmark split was frozen")
    for key, cell_line, scenario in (("calibration", *CALIBRATION), ("held_out", *HELD_OUT)):
        selected = scenario_rows(rows, cell_line, scenario)
        if manifest["splits"][key]["n_spheroids"] != len({row["fname"] for row in selected}):
            raise ValueError(f"{key} spheroid count differs from frozen manifest")


def run_fit(rows: list[dict], manifest: dict, output: Path) -> None:
    calibration = scenario_rows(rows, *CALIBRATION)
    held_out = scenario_rows(rows, *HELD_OUT)
    initial_calibration = manifest["initial_conditions"]["calibration_day2_mean_outer_um"]
    initial_held_out = manifest["initial_conditions"]["held_out_day2_mean_outer_um"]
    partial_calibration = MODEL_CONSTANTS["normoxia_o2_percent"]
    partial_held_out = MODEL_CONSTANTS["hypoxia_o2_percent"]

    spatial_parameters, spatial_calibration = fit_spatial(calibration, initial_calibration, partial_calibration)
    homogeneous_rate, homogeneous_calibration = fit_homogeneous(calibration, initial_calibration)

    critical_held_out = spatial_parameters["critical_radius_um"] * math.sqrt(
        partial_held_out / partial_calibration
    )
    held_out_days = sorted({row["day"] - MODEL_CONSTANTS["day_origin"] for row in held_out})
    spatial_held_out = simulate_spatial(
        spatial_parameters["growth_rate_per_day"],
        spatial_parameters["necrotic_loss_per_day"],
        critical_held_out,
        spatial_parameters["waste_radius_um"],
        initial_held_out,
        partial_held_out,
        held_out_days,
    )
    homogeneous_held_out = {
        day: {"outer": initial_held_out * math.exp(homogeneous_rate * day / 3.0),
              "necrotic": 0.0, "inhibited": 0.0, "hypoxic": 0.0}
        for day in held_out_days
    }

    results = {
        "freeze_data_sha256": manifest["data_sha256"],
        "fit": {
            "spatial_parameters": spatial_parameters,
            "homogeneous_growth_rate_per_day": homogeneous_rate,
            "transfer_critical_radius_held_out_um": critical_held_out,
        },
        "calibration": {
            "spatial": metrics(calibration, spatial_calibration),
            "homogeneous": metrics(calibration, homogeneous_calibration),
        },
        "held_out": {
            "spatial": metrics(held_out, spatial_held_out),
            "spatial_bootstrap": bootstrap_metrics(held_out, spatial_held_out),
            "homogeneous": metrics(held_out, homogeneous_held_out),
            "homogeneous_bootstrap": bootstrap_metrics(held_out, homogeneous_held_out),
        },
        "tolerances_um": manifest["tolerances_um"],
    }
    results["acceptance"] = {
        "rule": "per-readout RMSE <= calibration median within-day biological SD",
        "calibration_spatial": {
            readout: results["calibration"]["spatial"][readout]["rmse_um"]
            <= manifest["tolerances_um"]["calibration_median_within_day_sd"][readout]
            for readout in READOUTS
        },
        "held_out_spatial": {
            readout: results["held_out"]["spatial"][readout]["rmse_um"]
            <= manifest["tolerances_um"]["calibration_median_within_day_sd"][readout]
            for readout in READOUTS
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    write_csv(output / "predictions.csv", build_predictions(
        calibration, spatial_calibration, homogeneous_calibration, "calibration"
    ) + build_predictions(held_out, spatial_held_out, homogeneous_held_out, "held_out"))
    write_csv(output / "calibration-summary.csv",
              build_day_summary(calibration, spatial_calibration, homogeneous_calibration))
    write_csv(output / "held-out-summary.csv",
              build_day_summary(held_out, spatial_held_out, homogeneous_held_out))
    print(json.dumps(results, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="directory containing the three source workbooks")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze", action="store_true", help="write and freeze the benchmark manifest")
    parser.add_argument("--fit", action="store_true", help="fit calibration and evaluate held-out conditions")
    args = parser.parse_args()
    if args.extract:
        extract_measurements(args.extract, MEASUREMENTS)
        print(f"Wrote {MEASUREMENTS}")
        return
    rows = load_measurements()
    manifest_path = args.output / "freeze.json"
    if args.freeze or not args.fit:
        freeze(build_manifest(rows), args.output)
        if not args.fit:
            return
    if args.fit:
        if not manifest_path.is_file():
            raise SystemExit("Run --freeze before --fit")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["data_sha256"] != data_sha256(MEASUREMENTS):
            raise SystemExit("Measurement CSV does not match the frozen manifest")
        validate_manifest(manifest, rows, MEASUREMENTS)
        run_fit(rows, manifest, args.output)


if __name__ == "__main__":
    main()
