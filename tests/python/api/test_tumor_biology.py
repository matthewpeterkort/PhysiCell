"""Check the native fixture against the typed tissue API."""

from dataclasses import asdict
from pathlib import Path

import yaml
from physicell import (
    BoundaryChange,
    ContactGuidance,
    Cycle,
    DeathModel,
    GrowthControl,
    HypoxiaResponse,
    Mechanics,
    Metabolism,
    MichaelisMenten,
    MinimumSupply,
    Model,
    Motility,
    PhaseTransition,
    PressureInhibition,
    VesselExchange,
)

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "examples/tumor_biology/model.yaml"


def test_tissue_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = Model.from_yaml(MODEL, input_root=ROOT)
    inputs = model.settings
    for filename, source in (
        ("cells.csv", inputs["initial_conditions"]["cell_positions"]["filename"]),
        ("fibers.csv", inputs["matrix"]["geometry"]),
        ("vessels.csv", inputs["vascular_supply"]["geometry"]),
    ):
        assert not Path(source).is_absolute()
        assert (model.input_root / source).resolve(strict=True) == MODEL.with_name(filename)

    path = tmp_path / "tissue.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path)
    assert restored.cell_types[0].phenotype == model.cell_types[0].phenotype
    assert yaml.safe_load(restored.to_yaml()) == yaml.safe_load(model.to_yaml())


def test_typed_tissue_phenotype():
    model = Model.from_yaml(MODEL, input_root=ROOT)
    phenotype = model.get_cell_type("tumor").phenotype
    assert phenotype.cycle == Cycle(model="cycling_quiescent", transitions=[
        PhaseTransition(start_index=0, end_index=1, rate=100),
        PhaseTransition(start_index=1, end_index=0, rate=4, fixed_duration=True),
    ])
    assert phenotype.death == [DeathModel(model="apoptosis", rate=0), DeathModel(model="necrosis", rate=0)]
    assert phenotype.metabolism == Metabolism(uptake=(
        MichaelisMenten(substrate="glucose", max_rate=5.4, half_saturation=0.092),
    ))
    assert phenotype.growth == GrowthControl(
        nutrient=MinimumSupply(substrate="glucose", half_response=0.1, source="uptake"),
        crowding=PressureInhibition(half_response=1),
    )
    assert phenotype.adaptation == HypoxiaResponse(oxygen="oxygen", threshold=0.05, induction_time=1, recovery_time=2)
    assert phenotype.motility == Motility(enabled=True, speed=0.5, persistence_time=0)
    assert phenotype.mechanics == Mechanics(cell_cell_repulsion_strength=0, cell_cell_adhesion_strength=0)
    assert phenotype.matrix_response == ContactGuidance(strength=1)


def test_tissue_supply_and_timing():
    settings = yaml.safe_load(MODEL.read_text())
    assert settings["overall"]["max_time"] == 0.75
    for step in ("dt_diffusion", "dt_mechanics", "dt_phenotype"):
        assert settings["overall"][step] == 0.25
    assert settings["options"] == {"random_seed": 17, "disable_automated_spring_adhesions": True}
    assert settings["track_lineage"] is True
    switch = BoundaryChange(time=0.5, substrate="oxygen", concentration=0.2)
    assert settings["boundary_schedule"] == [asdict(switch)]
    exchange = VesselExchange(substrate="glucose", blood_concentration=1, permeability=5)
    assert settings["vascular_supply"]["exchange"] == [asdict(exchange)]
