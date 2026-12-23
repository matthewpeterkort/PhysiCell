"""Replay two synthetic plate configurations after export, with no study-specific importer."""

from pathlib import Path

import pytest
import yaml
from physicell.study import WellStudy
from physicell.study_profiles import digest

PILOT = Path(__file__).resolve().parents[3] / "examples/flat_well/profiles/pilot"


@pytest.mark.parametrize("drug,second_dose", [("gemcitabine", 1e-5), ("palbociclib", 0)])
def test_relocating_input_preserves_plating_and_exposure(tmp_path, drug, second_dose):
    study = WellStudy.from_yaml(PILOT / f"experiment.yaml#{drug}")
    control, exposed = study.resolve()
    assert control.plated_cells == exposed.plated_cells == 64
    assert control.plating_sha256 == exposed.plating_sha256 == digest(study.protocol.positions.csv_data.encode())
    assert control.seed == exposed.seed
    assert len(study.observation.fields) == 4
    assert study.observation.summary.thresholds == (0.8,)
    replay = WellStudy.from_yaml(study.write_yaml(tmp_path / "study.yaml"))
    _, replayed = replay.resolve()
    assert replayed.model.to_yaml() == exposed.model.to_yaml()
    model = yaml.safe_load(replayed.model.to_yaml())
    fluid = model["well_fluid"]
    assert int(fluid["layers"]) == 8 and "chemistry" not in fluid
    assert [float(x["fresh_mM"]["drug"]) for x in fluid["events"]] == [1e-5, second_dose]
    stocks = {s["name"]: s for s in model["microenvironment_setup"]["substrates"]}
    assert float(stocks["oxygen"]["initial_condition"]) == 0.2
    assert float(stocks["glucose"]["physical_parameter_set"]["diffusion_coefficient"]) == 36960
    (tmp_path / "study.yaml").write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        list(replay.resolve())
