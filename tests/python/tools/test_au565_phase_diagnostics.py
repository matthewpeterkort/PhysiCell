import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def test_completed_cycles_keep_selection_and_phase_intervals():
    path = Path(__file__).resolve().parents[3] / "scripts/au565/phase_diagnostics.py"
    spec = importlib.util.spec_from_file_location("au565_phase_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = pd.DataFrame([
        dict(start_min=0, outcome="division", s_entry_min=10, s_exit_min=20, division_min=30),
        dict(start_min=60, outcome="division", s_entry_min=120, synthesis_min=150, s_exit_min=240, division_min=300),
        dict(start_min=60, outcome="division", s_entry_min=120, s_exit_min=None, division_min=300),
        dict(start_min=60, outcome="censored", s_entry_min=120, s_exit_min=None, division_min=None),
    ])
    counts, complete = module.phase_diagnostics(rows, 60)
    assert counts == {"starts_at_or_after_treatment": 3, "divided": 2, "incomplete_divisions": 1, "complete_cycles": 1}
    assert complete.iloc[0][["g1_h", "s_h", "post_s_h", "sg2_h"]].tolist() == [1, 2, 1, 3]
    assert complete.iloc[0][["s_entry_to_synthesis_min", "synthesis_to_s_exit_h"]].tolist() == [30, 1.5]
    rows.loc[1, "s_exit_min"] = 100
    with pytest.raises(ValueError, match="out-of-order"):
        module.phase_diagnostics(rows, 60)
