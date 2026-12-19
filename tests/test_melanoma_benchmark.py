"""Checks for the frozen human melanoma spheroid benchmark."""

import math
import statistics

import pytest

from examples.tumor_biology.melanoma_benchmark import (
    CALIBRATION,
    HELD_OUT,
    MODEL_CONSTANTS,
    READOUTS,
    RESERVED_ADAPTATION,
    build_manifest,
    hypoxic_radius,
    inhibited_radius,
    load_measurements,
    necrotic_radius,
    scenario_rows,
    simulate_spatial,
)


@pytest.fixture(scope="module")
def rows():
    return load_measurements()


def test_frozen_split_counts_and_tolerances(rows):
    manifest = build_manifest(rows)
    calibration = scenario_rows(rows, *CALIBRATION)
    held_out = scenario_rows(rows, *HELD_OUT)
    assert len({row["fname"] for row in calibration}) == 57
    assert len({row["fname"] for row in held_out}) == 28
    assert manifest["splits"]["calibration"]["n_spheroids"] == 57
    assert manifest["splits"]["held_out"]["n_spheroids"] == 28
    assert set(manifest["splits"]["reserved_adaptation"]) == {
        f"{cell_line}:{scenario}" for cell_line, scenario in RESERVED_ADAPTATION
    }
    assert set(manifest["tolerances_um"]["calibration_median_within_day_sd"]) == set(READOUTS)
    assert manifest["initial_conditions"]["calibration_day2_mean_outer_um"] == pytest.approx(
        statistics.mean(row["outer"] for row in calibration if row["day"] == 2)
    )
    assert manifest["initial_conditions"]["held_out_day2_mean_outer_um"] == pytest.approx(
        statistics.mean(row["outer"] for row in held_out if row["day"] == 2)
    )
    assert all(row["hypoxic"] is not None for row in calibration)
    missing = [row for row in held_out if row["hypoxic"] is None]
    assert missing == []


def test_radius_roots_satisfy_model_relations():
    outer, critical, waste_scale = 280.0, 233.0, 226.0
    necrotic = necrotic_radius(outer, critical)
    assert 0 < necrotic < outer
    assert critical ** 2 == pytest.approx(
        outer ** 2 - 3 * necrotic ** 2 + 2 * necrotic ** 3 / outer, rel=1e-7
    )
    inhibited = inhibited_radius(outer, necrotic, critical, waste_scale)
    assert necrotic < inhibited < outer
    assert waste_scale ** 2 == pytest.approx(
        outer ** 2 - inhibited ** 2 - 2 * necrotic ** 3 * (1 / inhibited - 1 / outer), rel=1e-7
    )
    hypoxic = hypoxic_radius(outer, necrotic, critical, 21.0)
    assert necrotic < hypoxic < outer
    threshold = MODEL_CONSTANTS["hypoxic_o2_threshold_percent"]
    value = 21.0 * (
        1 - (outer ** 2 - hypoxic ** 2) / critical ** 2
        + 2 * necrotic ** 3 * (1 / hypoxic - 1 / outer) / critical ** 2
    )
    assert value == pytest.approx(threshold, rel=1e-7)


def test_no_necrosis_or_inhibition_recovers_exponential_growth():
    growth = 0.21
    predictions = simulate_spatial(growth, 0.0, 1e6, 1e6, 200.0, 21.0, [0, 2, 6])
    assert predictions[0]["necrotic"] == 0
    assert predictions[0]["inhibited"] == 0
    for day in (2, 6):
        assert predictions[day]["outer"] == pytest.approx(
            200.0 * math.exp(growth * day / 3.0), rel=1e-8
        )
