"""Nutrient kinetics, finite shared supply and the lifetime of realized fluxes."""

import math

import pytest
from physicell import (
    ATPAccounting,
    CellType,
    Conversion,
    Glycolysis,
    HypoxiaResponse,
    MediumChange,
    MembraneExchange,
    Metabolism,
    MichaelisMenten,
    Model,
    Phenotype,
    Substrate,
)
from resident_cases import ROOT

EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def test_typed_metabolism_round_trip(tmp_path):
    glucose = MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)
    metabolism = Metabolism(uptake=[glucose])
    cell = CellType(name="HCT116", id=0, phenotype=Phenotype(metabolism=metabolism))
    assert cell.phenotype.metabolism == metabolism
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    before = tumor.phenotype
    assert before.metabolism.uptake[0] == glucose
    assert len(before.metabolism.uptake) == 2
    tumor.configure(metabolism=metabolism)
    assert len(before.metabolism.uptake) == 2
    path = tmp_path / "edited.yaml"
    path.write_text(model.to_yaml())
    assert Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism == metabolism
    tumor.configure(metabolism=Metabolism())
    assert tumor.phenotype.metabolism.uptake == ()
    assert tumor.phenotype.cycle == before.cycle
    assert CellType(name="other", id=1).phenotype.metabolism is None
    with pytest.raises(ValueError, match="once"):
        Metabolism(uptake=[glucose, glucose])


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan, True, "1.0", None])
@pytest.mark.parametrize("key", ["max_rate", "half_saturation"])
def test_typed_kinetics_require_positive_finite_values(value, key):
    parameters = dict(substrate="oxygen", max_rate=3.81, half_saturation=0.00133)
    with pytest.raises(ValueError, match=key):
        MichaelisMenten(**{**parameters, key: value})


def test_typed_metabolism_rejects_unusable_inputs():
    with pytest.raises(TypeError, match="MichaelisMenten"):
        Metabolism(uptake=["glucose"])
    with pytest.raises(ValueError, match="substrate"):
        MichaelisMenten(substrate="  ", max_rate=1, half_saturation=1)


def test_typed_medium_schedule_round_trip_and_validation(tmp_path):
    changes = [
        MediumChange(time=0, substrate="glucose", action="replace", fraction=0.5, concentration=0.2),
        MediumChange(time=0.25, substrate="glucose", action="evaporate", fraction=0.2),
    ]
    base = Model.from_yaml(EXAMPLE)
    model = Model(settings=base.settings, medium_schedule=changes)
    rows = model.settings["medium_schedule"]
    assert rows[0]["action"] == "replace" and rows[0]["concentration"] == 0.2
    assert rows[1]["action"] == "evaporate" and rows[1]["fraction"] == 0.2
    assert "concentration" not in rows[1]
    with pytest.raises(ValueError, match="fraction"):
        MediumChange(time=0, substrate="glucose", fraction=1.1)
    with pytest.raises(ValueError, match="action"):
        MediumChange(time=0, substrate="glucose", action="mix", fraction=0.5)
    with pytest.raises(ValueError, match="Evaporation"):
        MediumChange(time=0, substrate="glucose", action="evaporate", fraction=1)
    with pytest.raises(ValueError, match="Evaporation"):
        MediumChange(time=0, substrate="glucose", action="evaporate", fraction=0.2, concentration=1)
    with pytest.raises(ValueError, match="fraction"):
        MediumChange(time=0, substrate="glucose", fraction=-0.1)
    with pytest.raises(ValueError, match="substrate"):
        MediumChange(time=0, substrate=" ", fraction=0.1)


@pytest.mark.parametrize("value,expected", [(True, True), (False, False),
                                             ("true", True), (" TRUE ", True),
                                             ("false", False), (" False ", False)])
def test_typed_share_voxel_response_boolean_round_trip(tmp_path, value, expected):
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    base = tumor.phenotype.metabolism
    settings = base._settings()
    settings["share_voxel_response"] = value
    restored = Metabolism._read(settings)
    assert restored.share_voxel_response is expected
    tumor.configure(metabolism=restored)
    path = tmp_path / "hybrid.yaml"
    path.write_text(model.to_yaml())
    reread = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert reread.share_voxel_response is expected


@pytest.mark.parametrize("value", ["yes", "1", 1, None, "on"])
def test_typed_share_voxel_response_rejects_other_values(value):
    with pytest.raises(ValueError, match="share_voxel_response"):
        Metabolism._read({"uptake": [], "share_voxel_response": value})
    with pytest.raises(TypeError, match="share_voxel_response"):
        Metabolism(share_voxel_response=value)


def test_typed_membrane_round_trip_and_removal(tmp_path):
    glucose = MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)
    exchange = MembraneExchange(substrate="glucose", kin=83.4, kout=83.4,
                                initial_concentration=0.25, lysis_release_fraction=0.25,
                                ingestion_transfer_fraction=0.75)
    metabolism = Metabolism(uptake=[glucose], membrane=[exchange])
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "membrane.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("HCT116")
    assert restored.phenotype.metabolism == metabolism
    assert restored.phenotype.metabolism.membrane[0].initial_concentration == pytest.approx(0.25)
    assert restored.phenotype.metabolism.membrane[0].lysis_release_fraction == pytest.approx(0.25)
    assert restored.phenotype.metabolism.membrane[0].ingestion_transfer_fraction == pytest.approx(0.75)
    restored.configure(metabolism=Metabolism(uptake=[glucose]))
    assert restored.phenotype.metabolism.membrane == ()
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(uptake=[glucose], membrane=[MembraneExchange(
            substrate="oxygen", kin=1, kout=1)])
    with pytest.raises(ValueError, match="only once per substrate"):
        Metabolism(uptake=[glucose], membrane=[exchange, exchange])
    with pytest.raises(ValueError, match="only once per substrate"):
        Metabolism(uptake=[glucose], membrane=[exchange, MembraneExchange(
            substrate="glucose", kin=2, kout=2)])


@pytest.mark.parametrize("change,message", [
    ({"substrate": " "}, "substrate"),
    ({"kin": 0}, "kin"),
    ({"kin": -1}, "kin"),
    ({"kout": math.inf}, "kout"),
    ({"initial_concentration": -0.1}, "initial_concentration"),
    ({"lysis_release_fraction": -0.1}, "lysis_release_fraction"),
    ({"lysis_release_fraction": 1.1}, "lysis_release_fraction"),
    ({"ingestion_transfer_fraction": -0.1}, "ingestion_transfer_fraction"),
    ({"ingestion_transfer_fraction": 1.1}, "ingestion_transfer_fraction"),
])
def test_typed_membrane_rejects_unusable_inputs(change, message):
    with pytest.raises(ValueError, match=message):
        MembraneExchange(**{"substrate": "glucose", "kin": 1, "kout": 1, **change})


def test_membrane_optional_fractions_default_inert():
    exchange = MembraneExchange(substrate="glucose", kin=1, kout=1)
    assert exchange.initial_concentration == 0
    assert exchange.lysis_release_fraction == 0
    assert exchange.ingestion_transfer_fraction == 0


def test_typed_atp_accounting_round_trip_and_validation(tmp_path):
    glucose = MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)
    oxygen = MichaelisMenten(substrate="oxygen", max_rate=3.81, half_saturation=0.00133)
    accounting = ATPAccounting(
        oxygen="oxygen", lactate="lactate", p_to_o2=5.45, leak_weight=0.1,
        atp_linked_fraction=0.7, leak_fraction=0.2, glycolytic_atp_per_lactate=1.0)
    metabolism = Metabolism(
        uptake=[glucose, oxygen], glycolysis=Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5), atp=accounting)
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "atp.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("HCT116")
    assert restored.phenotype.metabolism.atp == accounting
    restored.configure(metabolism=Metabolism(uptake=[glucose, oxygen],
                                             glycolysis=Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5)))
    assert restored.phenotype.metabolism.atp is None
    with pytest.raises(ValueError, match="different substrates"):
        ATPAccounting(oxygen="lactate", lactate="lactate", p_to_o2=5.45, leak_weight=0.1,
                      atp_linked_fraction=0.7, leak_fraction=0.2, glycolytic_atp_per_lactate=1)
    with pytest.raises(ValueError, match="sum above one"):
        ATPAccounting(oxygen="oxygen", lactate="lactate", p_to_o2=5.45, leak_weight=0.1,
                      atp_linked_fraction=0.8, leak_fraction=0.3, glycolytic_atp_per_lactate=1)
    with pytest.raises(ValueError, match="requires release"):
        Metabolism(uptake=[glucose, oxygen],
                   glycolysis=Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5),
                   atp=ATPAccounting(oxygen="oxygen", lactate="glutamate", p_to_o2=5.45,
                                     leak_weight=0.1, atp_linked_fraction=0.7, leak_fraction=0.2,
                                     glycolytic_atp_per_lactate=1))
    with pytest.raises(TypeError, match="ATPAccounting"):
        Metabolism(uptake=[glucose, oxygen],
                   glycolysis=Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5),
                   atp={})


def test_glycolysis_round_trip_and_removal(tmp_path):
    glucose = MichaelisMenten(substrate="sugar", max_rate=4, half_saturation=1)
    pathway = Glycolysis(glucose="sugar", lactate="product", lactate_per_glucose=1,
                         hypoxic_lactate_per_glucose=1.8)
    metabolism = Metabolism(uptake=[glucose], glycolysis=pathway)
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "metabolism.yaml"
    path.write_text(model.to_yaml())
    edited = Model.from_yaml(path).get_cell_type("HCT116")
    assert edited.phenotype.metabolism == metabolism
    edited.configure(metabolism=Metabolism(uptake=[glucose]))
    assert edited.phenotype.metabolism.glycolysis is None
    assert tumor.phenotype.metabolism == metabolism
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(glycolysis=pathway)


def test_hypoxic_uptake_factor_round_trip(tmp_path):
    glucose = MichaelisMenten(substrate="glucose", max_rate=5.4, half_saturation=0.092)
    oxygen = MichaelisMenten(substrate="oxygen", max_rate=3.81, half_saturation=0.00133,
                             hypoxic_uptake_factor=0.25)
    model = Model.from_yaml(EXAMPLE)
    tumor = model.get_cell_type("HCT116")
    tumor.configure(metabolism=Metabolism(uptake=[glucose, oxygen]),
                    adaptation=HypoxiaResponse(oxygen="oxygen", threshold=0.05,
                                               induction_time=1, recovery_time=2))
    path = tmp_path / "hypoxic-uptake.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("HCT116")
    assert restored.phenotype.metabolism.uptake[1].hypoxic_uptake_factor == 0.25
    assert restored.phenotype.metabolism == tumor.phenotype.metabolism
    with pytest.raises(ValueError, match="hypoxic_uptake_factor"):
        MichaelisMenten(substrate="oxygen", max_rate=3.81, half_saturation=0.00133,
                        hypoxic_uptake_factor=0)
    with pytest.raises(TypeError, match="unexpected keyword"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1,
                   hypoxic_uptake_factor=2)


def test_glycolysis_requires_explicit_substrates_and_migrates_factor():
    with pytest.raises(TypeError):
        Glycolysis(lactate_per_glucose=1)
    with pytest.raises(ValueError, match="explicit glucose and lactate"):
        Metabolism._read({"uptake": [], "glycolysis": {"lactate_per_glucose": 1}})
    with pytest.raises(ValueError, match="moved to uptake"):
        Metabolism._read({"uptake": [], "glycolysis": {
            "glucose": "glucose", "lactate": "lactate",
            "lactate_per_glucose": 1, "hypoxic_uptake_factor": 2}})
    with pytest.raises(ValueError, match="between zero and two"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=2.1)


@pytest.mark.parametrize("change", [
    {"glucose": "lactate"}, {"lactate": ""}, {"lactate_per_glucose": 2.1},
    {"lactate_per_glucose": -0.1}, {"hypoxic_lactate_per_glucose": math.nan},
])
def test_invalid_glycolysis_inputs(change):
    with pytest.raises(ValueError):
        Glycolysis(**{"glucose": "glucose", "lactate": "lactate",
                      "lactate_per_glucose": 1, **change})


def test_conversion_round_trip_and_conflicts(tmp_path):
    glutamine = MichaelisMenten(substrate="glutamine", max_rate=2.0, half_saturation=0.5)
    conversion = Conversion(substrate="glutamine", product="glutamate",
                            yield_per_uptake=0.5, hypoxic_yield_per_uptake=0.75)
    metabolism = Metabolism(uptake=[glutamine], conversions=[conversion])
    model = Model(
        substrates=[Substrate(name="glutamine", units="mM", initial_concentration=1),
                    Substrate(name="glutamate", units="mM")],
        cell_types=[CellType(name="HCT116", id=0, phenotype=Phenotype(metabolism=metabolism))],
    )
    path = tmp_path / "conversion.yaml"
    path.write_text(model.to_yaml())
    restored = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert restored == metabolism
    assert restored.conversions[0].hypoxic_yield_per_uptake == 0.75
    with pytest.raises(ValueError, match="different"):
        Conversion(substrate="glutamine", product="glutamine", yield_per_uptake=1)
    with pytest.raises(ValueError, match="yield_per_uptake"):
        Conversion(substrate="glutamine", product="glutamate", yield_per_uptake=-0.1)
    with pytest.raises(ValueError, match="requires uptake"):
        Metabolism(uptake=[glutamine], conversions=[Conversion(
            substrate="glucose", product="lactate", yield_per_uptake=1)])
    with pytest.raises(ValueError, match="once per product"):
        Metabolism(uptake=[glutamine], glycolysis=Glycolysis(
            glucose="glutamine", lactate="glutamate", lactate_per_glucose=1),
            conversions=[conversion])
    another = Conversion(substrate="glutamine", product="glutamate", yield_per_uptake=1)
    with pytest.raises(ValueError, match="once per product"):
        Metabolism(uptake=[glutamine], conversions=[conversion, another])
