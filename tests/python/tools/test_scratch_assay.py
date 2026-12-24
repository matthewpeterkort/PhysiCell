import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_scratch_model_keeps_paper_field_and_editable_controls():
    spec = importlib.util.spec_from_file_location(
        "scratch_experiment", ROOT / "examples/scratch_assay/experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.load_model(ROOT / "examples/scratch_assay/experiment.yaml", "baseline")
    settings = model.settings
    cells = settings["initial_conditions"]["cell_positions"]["cells"]
    expected = [
        {"position_um": [x, y, 0]}
        for x in (*range(5, 196, 10), *range(305, 496, 10))
        for y in range(5, 496, 10)
    ]
    assert cells == expected
    assert float(settings["domain"]["x_max"]) == 500
    assert float(settings["overall"]["max_time"]) == 1440
    assert float(settings["save"]["full_data"]["interval"]) == 30
    cell = settings["cell_definitions"][0]["phenotype"]
    assert float(cell["motility"]["speed"]) > 0
    assert float(cell["cycle"]["phase_transition_rates"][0]["value"]) > 0

    no_motility = module.load_model(ROOT / "examples/scratch_assay/experiment.yaml", "no-motility").settings
    assert float(no_motility["cell_definitions"][0]["phenotype"]["motility"]["speed"]) == 0
    no_motility_rate = no_motility["cell_definitions"][0]["phenotype"]["cycle"]["phase_transition_rates"][0]["value"]
    assert float(no_motility_rate) == float(cell["cycle"]["phase_transition_rates"][0]["value"])

    no_division = module.load_model(ROOT / "examples/scratch_assay/experiment.yaml", "no-division").settings
    no_division_rate = no_division["cell_definitions"][0]["phenotype"]["cycle"]["phase_transition_rates"][0]["value"]
    assert float(no_division_rate) == 0
    assert float(no_division["cell_definitions"][0]["phenotype"]["motility"]["speed"]) == float(cell["motility"]["speed"])


def test_gap_measurement_uses_cell_positions_and_sizes():
    spec = importlib.util.spec_from_file_location(
        "scratch_experiment", ROOT / "examples/scratch_assay/experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Frame:
        simulation_time = 30
        cell_count = 2

        def cell_column(self, name):
            return {"position": np.array([[250, 250, 0], [50, 50, 0]]),
                    "total_volume": np.array([4 * np.pi * 5**3 / 3] * 2)}[name]

    result = module.measure(Frame(), {"field_um": [0, 500, 0, 500], "initial_gap_um": [200, 300],
                                      "raster_spacing_um": 1})
    assert result["centers_in_initial_gap"] == 1
    assert result["initial_gap_uncovered_um2"] == pytest.approx(50000 - np.pi * 25, abs=4)
    assert result["initial_gap_covered_fraction"] == pytest.approx(np.pi * 25 / 50000, abs=0.0001)
