import importlib.util
from pathlib import Path

import numpy as np
import pytest
from physicell import Model


ROOT = Path(__file__).resolve().parents[3]


def test_scratch_model_keeps_paper_field_and_editable_controls():
    model = Model.from_yaml(ROOT / "examples/scratch_assay/model.yaml")
    settings = model.settings
    assert len(settings["initial_conditions"]["cell_positions"]["cells"]) == 2000
    assert float(settings["domain"]["x_max"]) == 500
    assert float(settings["overall"]["max_time"]) == 1440
    assert float(settings["save"]["full_data"]["interval"]) == 30
    cell = settings["cell_definitions"][0]["phenotype"]
    assert float(cell["motility"]["speed"]) > 0
    assert float(cell["cycle"]["phase_transition_rates"][0]["value"]) > 0


def test_gap_measurement_uses_cell_positions_and_sizes():
    spec = importlib.util.spec_from_file_location("scratch_analysis", ROOT / "examples/scratch_assay/analyze.py")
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
