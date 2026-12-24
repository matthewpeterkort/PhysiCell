"""Replay two synthetic plate configurations after export, with no study-specific importer."""

from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path

import pytest
import yaml
from physicell.experiments import StudySet
from physicell.study import WellStudy
from physicell.study_profiles import canonical, digest

PILOT = Path(__file__).resolve().parents[3] / "examples/flat_well/profiles/pilot"


def test_expanded_wells_share_a_plate_and_track_exported_drug():
    experiment = StudySet.from_yaml(PILOT / "experiment.yaml#au565-gemcitabine-series")
    study = experiment.arm("expanded")
    study = replace(study, protocol=replace(study.protocol, plated_cells=12))
    vehicle, treated = islice(study.resolve(), 2)
    assert vehicle.plating_sha256 == treated.plating_sha256
    assert vehicle.seed == treated.seed
    assert study.observation.exchange_sides["0"] == "post_exchange"
    for case, dose in ((vehicle, 0), (treated, 5e-6)):
        fluid = case.model.settings["well_fluid"]
        assert [event["fresh_mM"]["drug"] for event in fluid["events"]] == [dose, dose]
        tags = fluid["chemistry"]["inventories"]
        assert {name for name, row in tags.items() if row.get("drug") == 1} == {"drug", "complex", "dFdU"}
    phenotype = treated.model.settings["cell_definitions"][0]["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    pools = {s["name"]: s for s in chemistry["species"]}
    assert pools["deaminated"]["substrate"] == "dFdU"
    replicase = chemistry["replication"]["forks"]["polymerase"]
    assert replicase["analog_km_mM"] / replicase["nucleotide_km_mM"] == pytest.approx(22.9)
    proteins = {row["name"] for row in phenotype["protein_synthesis"]["proteins"]}
    assert {replicase["enzyme"], "BAX", "BCL2", "pro3", "pro9", "Apaf", "XIAP", "mitochondrial_c"} <= proteins
    disabled = study.with_parameters({"bim_supply": (0, "fmol/min")}, reason="Isolate the JUN to BIM path")
    changed = next(disabled.resolve())
    assert changed.plating_sha256 == vehicle.plating_sha256
    new = changed.model.settings["cell_definitions"][0]["phenotype"]["protein_synthesis"]["proteins"]
    assert next(item for item in new if item["name"] == "BIM")["synthesis_fmol_per_min"] == 0
    with pytest.raises(ValueError, match="Unit conflict"):
        study.with_parameters({"replicase_supply": (1, "mM")}, reason="Invalid production units")


@pytest.mark.parametrize("drug,second_dose", [("gemcitabine", 1e-5), ("palbociclib", 0)])
def test_relocating_input_preserves_plating_and_exposure(tmp_path, drug, second_dose):
    study = WellStudy.from_yaml(PILOT / f"experiment.yaml#{drug}")
    control, exposed = study.resolve()
    assert control.plated_cells == exposed.plated_cells == 64
    assert control.plating_sha256 == exposed.plating_sha256 == digest(canonical(asdict(study.protocol.positions)).encode())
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
