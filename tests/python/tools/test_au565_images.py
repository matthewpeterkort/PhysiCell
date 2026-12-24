import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def test_reporter_threshold_sensitivity_excludes_invalid_ratios():
    path = Path(__file__).resolve().parents[3] / "scripts/au565/images.py"
    spec = importlib.util.spec_from_file_location("au565_images", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cells = pd.DataFrame({"plate": ["A", "A", "A", "B"], "ratio": [0.9, 1.0, None, 1.1]})
    result = module.threshold_sensitivity(cells, [1.0, 1.2]).set_index(["plate", "threshold"])
    assert result.loc[("A", 1.0), "nuclei"] == 3
    assert result.loc[("A", 1.0), "valid"] == 2
    assert result.loc[("A", 1.0), "sg2_fraction"] == 0.5
    assert result.loc[("A", 1.2), "sg2_fraction"] == 1.0
    assert result.loc[("B", 1.0), "sg2_fraction"] == 0.0
    with pytest.raises(ValueError, match="positive and finite"):
        module.threshold_sensitivity(cells, [float("nan")])
