"""Nutrient kinetics, finite shared supply and the lifetime of realized fluxes."""

import math
from copy import deepcopy

import numpy as np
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
    Snapshot,
    Substrate,
)
from resident_cases import ROOT, launch, read_model, write_model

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


def medium_event_model():
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.25, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    model["microenvironment_setup"]["substrates"][0]["initial_condition"] = 1.0
    model["cell_definitions"][0]["phenotype"].pop("metabolism", None)
    model["medium_schedule"] = [
        {"time": 0, "substrate": "glucose", "action": "replace", "fraction": 0.5, "concentration": 0.2},
        {"time": 0.25, "substrate": "glucose", "action": "evaporate", "fraction": 0.2},
    ]
    return model


@pytest.mark.gpu
def test_medium_replace_evaporate_and_checkpoint_cursor(tmp_path):
    model = medium_event_model()
    state = tmp_path / "medium.pc"
    final = simulate(model, tmp_path / "archive", "--checkpoint", state, "--checkpoint-interval", "0.2")
    initial = Snapshot(tmp_path / "archive/frames/initial.json")
    first = Snapshot(tmp_path / "archive/frames/output00000001.json")
    assert float(initial.substrate("glucose")[0]) == pytest.approx(1.0)
    assert float(first.substrate("glucose")[0]) == pytest.approx(0.6, abs=1e-6)
    assert float(final.substrate("glucose")[0]) == pytest.approx(0.75, abs=1e-6)
    assert float(final.substrate("oxygen")[0]) == pytest.approx(0.2, abs=1e-6)
    resumed = simulate(model, tmp_path / "resumed", "--resume", state)
    np.testing.assert_array_equal(final.fields(), resumed.fields())
    np.testing.assert_array_equal(final.cells(), resumed.cells())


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


@pytest.mark.gpu
def test_large_atp_checkpoint_round_trip_beyond_projection_batch(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.5, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["domain"].update(x_min=0, x_max=200, y_min=0, y_max=200,
                           z_min=-25, z_max=25, dx=20, dy=20, dz=50, use_2D=True)
    model["save"]["full_data"]["interval"] = 0.5
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 0.35
    fields[1]["initial_condition"] = 0.17
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
    phenotype["metabolism"] = {
        "uptake": [
            {"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092},
            {"substrate": "oxygen", "max_rate": 3.81, "half_saturation": 0.00133},
        ],
        "glycolysis": {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5},
        "atp": {
            "oxygen": "oxygen", "lactate": "lactate", "p_to_o2": 5.45,
            "leak_weight": 0.1, "atp_linked_fraction": 0.7, "leak_fraction": 0.2,
            "glycolytic_atp_per_lactate": 1.0,
        },
    }
    count = 8203
    positions = tmp_path / "positions.csv"
    rows = ["x,y,z,type"]
    for index in range(count):
        rows.append(f"{2 * (index % 91)},{2 * (index // 91)},0,HCT116")
    positions.write_text("\n".join(rows) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(tmp_path), "filename": positions.name}}
    model["user_parameters"]["number_of_cells"]["value"] = 0
    state = tmp_path / "large.pc"
    original = simulate(model, tmp_path / "original", "--capacity", str(count + 21),
                        "--checkpoint", str(state), "--checkpoint-interval", "0.5")
    assert state.stat().st_size > 0
    assert original.cell_count == count
    # The checkpoint is written at t=0.5 and resume must continue the final step to t=0.75.
    assert float(original.simulation_time) == pytest.approx(0.75)
    assert float(original.cell_column("atp_total").max()) > 0
    resumed = simulate(model, tmp_path / "resumed", "--capacity", str(count + 21),
                       "--resume", str(state))
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())


@pytest.mark.gpu
def test_atp_production_columns_and_rule(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    cell = model["cell_definitions"][0]
    cell["custom_data"] = {"response": {"value": 0}}
    phenotype = cell["phenotype"]
    phenotype["metabolism"] = {
        "uptake": [
            {"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092},
            {"substrate": "oxygen", "max_rate": 3.81, "half_saturation": 0.00133},
        ],
        "glycolysis": {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5},
        "atp": {
            "oxygen": "oxygen", "lactate": "lactate", "p_to_o2": 5.45,
            "leak_weight": 0.1, "atp_linked_fraction": 0.7, "leak_fraction": 0.2,
            "glycolytic_atp_per_lactate": 1.0,
        },
    }
    final = simulate(model, tmp_path / "atp", rules=(
        "HCT116,total ATP production,increases,custom:response,2,1,1,0\n"))
    oxygen = float(final.cell_column("metabolic_uptake_oxygen")[0])
    lactate = float(final.cell_column("metabolic_release_lactate")[0])
    oxidative = float(final.cell_column("atp_oxidative")[0])
    glycolytic = float(final.cell_column("atp_glycolytic")[0])
    total = float(final.cell_column("atp_total")[0])
    assert float(final.cell_column("oxygen_atp_linked")[0]) == pytest.approx(0.7 * oxygen, rel=1e-5)
    assert float(final.cell_column("oxygen_leak")[0]) == pytest.approx(0.2 * oxygen, rel=1e-5)
    assert float(final.cell_column("oxygen_unassigned")[0]) == pytest.approx(0.1 * oxygen, rel=1e-5)
    assert oxidative == pytest.approx(5.45 * (0.7 * oxygen + 0.1 * 0.2 * oxygen), rel=1e-5)
    assert glycolytic == pytest.approx(lactate, rel=1e-5)
    assert total == pytest.approx(oxidative + glycolytic, rel=1e-6)
    assert float(final.cell_column("response")[0]) == pytest.approx(2 * total / (1 + total), rel=1e-4)
    assert all("pool" not in item["name"] for item in final.metadata["cells"]["columns"]
               if "atp" in item["name"])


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


def simulate(model, root, *flags, rules=None):
    root.mkdir()
    if rules:
        (root / "rules.csv").write_text(rules)
        model["cell_rules"] = [{"enabled": True, "folder": str(root), "filename": "rules.csv"}]
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames, "--snapshots", "on", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


def seed_cells(model, directory, cells):
    (directory / "cells.csv").write_text("x,y,z,type\n" + "\n".join(cells) + "\n")
    model["initial_conditions"] = {"cell_positions": {
        "enabled": True, "type": "csv", "folder": str(directory), "filename": "cells.csv"
    }}
    model["user_parameters"]["number_of_cells"]["value"] = 0


def membrane_model():
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    model["microenvironment_setup"]["substrates"][0]["initial_condition"] = 0.1
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "membrane": [{"substrate": "glucose", "kin": 83.4, "kout": 83.4,
                      "initial_concentration": 1.0}],
    }
    return model


@pytest.mark.gpu
def test_membrane_export_balance_and_initial_pool(tmp_path):
    model = membrane_model()
    final = simulate(model, tmp_path / "archive")
    initial = Snapshot(tmp_path / "archive/frames/initial.json")
    volume = float(initial.cell_column("total_volume")[0])
    initial_pool = 1.0 * volume * 1e-3
    assert float(initial.cell_column("intracellular_glucose")[0]) == pytest.approx(1.0, rel=1e-5)
    assert float(initial.cell_column("metabolic_uptake_glucose")[0]) == 0
    assert float(initial.cell_column("metabolic_consumption_glucose")[0]) == 0
    uptake = float(final.cell_column("metabolic_uptake_glucose")[0])
    consumption = float(final.cell_column("metabolic_consumption_glucose")[0])
    concentration = float(final.cell_column("intracellular_glucose")[0])
    assert uptake < 0
    assert consumption > 0
    assert 0 <= concentration < 1
    final_pool = concentration * float(final.cell_column("total_volume")[0]) * 1e-3
    voxel_volume = final.mesh.voxel_volume
    initial_field = 0.1 * voxel_volume / 1000.0
    final_field = float(final.substrate("glucose")[0]) * voxel_volume / 1000.0
    assert final_field + final_pool + consumption * 0.25 == pytest.approx(
        initial_field + initial_pool, abs=2e-5)
    assert uptake == pytest.approx(-(final_field - initial_field) / 0.25, abs=1e-4)
    assert uptake == pytest.approx((final_pool - initial_pool) / 0.25 + consumption, abs=2e-5)


@pytest.mark.gpu
def test_membrane_glycolysis_uses_consumed_not_imported_glucose(tmp_path):
    model = membrane_model()
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    fields[0]["initial_condition"] = 0.5
    metabolism = model["cell_definitions"][0]["phenotype"]["metabolism"]
    metabolism["membrane"][0]["initial_concentration"] = 0.0
    metabolism["glycolysis"] = {"glucose": "glucose", "lactate": "lactate",
                                "lactate_per_glucose": 1.5}
    final = simulate(model, tmp_path / "release")
    uptake = float(final.cell_column("metabolic_uptake_glucose")[0])
    consumption = float(final.cell_column("metabolic_consumption_glucose")[0])
    release = float(final.cell_column("metabolic_release_lactate")[0])
    assert uptake > consumption > 0
    assert release == pytest.approx(1.5 * consumption, rel=1e-5)
    assert release != pytest.approx(1.5 * uptake, rel=1e-3)


@pytest.mark.gpu
def test_membrane_lysis_release_fraction_and_restart(tmp_path):
    model = membrane_model()
    model["overall"].update(max_time=0.25, dt_diffusion=0.1, dt_phenotype=0.1, dt_mechanics=0.1)
    model["save"]["full_data"]["interval"] = 0.1
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 0.1
    cell = model["cell_definitions"][0]
    cell["phenotype"]["death"] = [
        {"code": 100, "name": "apoptosis", "death_rate": 0},
        {"code": 101, "name": "necrosis", "death_rate": 100, "parameters": {
            "relative_rupture_volume": 1.01, "unlysed_fluid_change_rate": 10,
            "lysed_fluid_change_rate": 0.08, "nuclear_biomass_change_rate": 0,
            "cytoplasmic_biomass_change_rate": 0, "calcification_rate": 0}},
    ]
    phenotype = cell["phenotype"]
    phenotype["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    phenotype["metabolism"]["membrane"][0].update(
        kin=1e-9, kout=1e-9, initial_concentration=1.0, lysis_release_fraction=0.5)
    state = tmp_path / "lysis.pc"
    final = simulate(model, tmp_path / "archive", "--checkpoint", state, "--checkpoint-interval", "0.25")
    initial = Snapshot(tmp_path / "archive/frames/initial.json")
    assert float(initial.cell_column("fraction_released_at_death")[0, 0]) == pytest.approx(0.5)
    volume = float(initial.cell_column("total_volume")[0])
    voxel_volume = initial.mesh.voxel_volume
    pool = 1.0 * volume * 1e-3
    assert float(final.cell_column("dead")[0]) == 1
    assert float(final.cell_column("intracellular_glucose")[0]) == 0
    assert float(final.cell_column("fraction_released_at_death")[0, 0]) == pytest.approx(0.5)
    expected = 0.1 + 0.5 * pool * 1000.0 / voxel_volume
    assert float(final.substrate("glucose")[0]) == pytest.approx(expected, abs=2e-5)
    resumed = simulate(model, tmp_path / "resumed", "--resume", state)
    np.testing.assert_array_equal(final.fields(), resumed.fields())
    np.testing.assert_array_equal(final.cells(), resumed.cells())


@pytest.mark.gpu
def test_membrane_release_on_apoptotic_removal(tmp_path):
    model = membrane_model()
    model["overall"].update(max_time=0.3, dt_diffusion=0.1, dt_phenotype=0.1, dt_mechanics=0.1)
    model["save"]["full_data"]["interval"] = 0.1
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 0.1
    cell = model["cell_definitions"][0]
    cell["phenotype"]["death"] = [
        {"code": 100, "name": "apoptosis", "death_rate": 100,
         "phase_durations": [{"index": 0, "fixed_duration": True, "value": 0.05}]},
        {"code": 101, "name": "necrosis", "death_rate": 0},
    ]
    cell["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    cell["phenotype"]["metabolism"]["membrane"][0].update(
        kin=1e-9, kout=1e-9, initial_concentration=1.0, lysis_release_fraction=0.5)
    final = simulate(model, tmp_path / "apoptosis")
    initial = Snapshot(tmp_path / "apoptosis/frames/initial.json")
    assert final.cell_count == 0
    volume = float(initial.cell_column("total_volume")[0])
    voxel_volume = initial.mesh.voxel_volume
    expected = 0.1 + 0.5 * (volume * 1e-3) * 1000.0 / voxel_volume
    assert float(final.substrate("glucose")[0]) == pytest.approx(expected, abs=2e-5)


@pytest.mark.gpu
def test_membrane_pool_division_and_rule_signals(tmp_path):
    model = membrane_model()
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 1.0
    cell = model["cell_definitions"][0]
    cell["custom_data"] = {"response": {"value": 0}}
    cell["phenotype"]["cycle"] = {"code": 5, "phase_transition_rates": [
        {"start_index": 0, "end_index": 0, "fixed_duration": True, "value": 100}]}
    phenotype = cell["phenotype"]
    phenotype["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    phenotype["metabolism"]["membrane"][0]["kin"] = 1e-9
    phenotype["metabolism"]["membrane"][0]["kout"] = 1e-9
    phenotype["metabolism"]["membrane"][0]["initial_concentration"] = 0.5
    model["overall"]["dt_phenotype"] = 0.25
    final = simulate(model, tmp_path / "division", "--capacity", "4",
                     rules="HCT116,intracellular concentration of glucose,increases,custom:response,2,0.5,1,0\n")
    assert final.cell_count == 2
    np.testing.assert_allclose(final.cell_column("intracellular_glucose"), [0.5] * 2, rtol=1e-5)
    np.testing.assert_allclose(final.cell_column("total_volume"), [1247.0] * 2, rtol=1e-5)
    response = final.cell_column("response")
    assert np.all(response > 0)
    assert np.all(response < 2)
    expected = 2 * final.cell_column("intracellular_glucose") / (0.5 + final.cell_column("intracellular_glucose"))
    np.testing.assert_allclose(response, expected, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("transfer", "expected"),
                         [(1.0, 0.5), (0.5, 0.25), (0.0, 0.0), (None, 0.0)])
def test_membrane_pool_transfers_on_ingestion(tmp_path, transfer, expected):
    model = membrane_model()
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 1.0
    eater = model["cell_definitions"][0]
    eater["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    eater["phenotype"]["metabolism"]["membrane"][0].update(kin=1e-9, kout=1e-9, initial_concentration=0.0)
    idle = deepcopy(eater)
    idle.update(name="idle", ID=1)
    idle["phenotype"]["metabolism"] = deepcopy(eater["phenotype"]["metabolism"])
    idle["phenotype"]["metabolism"]["membrane"][0]["initial_concentration"] = 1.0
    if transfer is None:
        eater["phenotype"]["metabolism"]["membrane"][0].pop("ingestion_transfer_fraction", None)
    else:
        eater["phenotype"]["metabolism"]["membrane"][0]["ingestion_transfer_fraction"] = transfer
    model["cell_definitions"].append(idle)
    eater["phenotype"]["cell_interactions"] = {
        "live_phagocytosis_rates": [{"name": "idle", "value": 100}]}
    seed_cells(model, tmp_path, ["0,0,0,HCT116", "2,0,0,idle"])
    final = simulate(model, tmp_path / "ingest", "--capacity", "8")
    assert final.cell_count == 1
    assert final.cell_column("cell_type").tolist() == [0]
    assert float(final.cell_column("intracellular_glucose")[0]) == pytest.approx(expected, rel=1e-5, abs=1e-7)
    assert float(final.cell_column("total_volume")[0]) == pytest.approx(4988.0, rel=1e-5)
    assert float(final.cell_column("fraction_transferred_when_ingested")[0, 0]) == pytest.approx(
        0.0 if transfer is None else transfer)


@pytest.mark.gpu
def test_membrane_pool_initializes_scheduled_insertion(tmp_path):
    model = membrane_model()
    model["overall"]["max_time"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields[0]["initial_condition"] = 0.5
    eater = model["cell_definitions"][0]
    eater["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 1e-12
    eater["phenotype"]["metabolism"]["membrane"][0].update(kin=1e-9, kout=1e-9, initial_concentration=0.5)
    model["cell_definitions"].append({
        "name": "new", "ID": 1, "parent_type": "HCT116", "phenotype": {}})
    seed_cells(model, tmp_path, ["0,0,0,HCT116"])
    insertion = tmp_path / "insert.csv"
    insertion.write_text("x,y,z,type\n40,0,0,new\n")
    model["cell_insertions"] = [{"time": 0.25, "positions": str(insertion)}]
    final = simulate(model, tmp_path / "inserted", "--capacity", "8")
    assert final.cell_count == 2
    assert sorted(final.cell_column("cell_type").tolist()) == [0, 1]
    np.testing.assert_allclose(final.cell_column("intracellular_glucose"), [0.5] * 2, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["compact", "legacy"])
def test_experiment_and_restart(tmp_path, layout):
    model = read_model(EXAMPLE)
    state = tmp_path / "state.pc"
    flags = ("--snapshot-format", layout)
    original = simulate(model, tmp_path / "original", *flags, "--checkpoint", state, "--checkpoint-interval", "32")
    resumed = simulate(model, tmp_path / "resumed", *flags, "--resume", state)
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    assert original.simulation_time == 60
    # The exact solution satisfies C0 - Ct + Km ln(C0 / Ct) = Vmax * t / volume.
    for substrate, c0, vmax, km in [("glucose", 1, 4.272, 0.092), ("oxygen", 0.2, 3.81, 0.00133)]:
        c = float(original.substrate(substrate)[0])
        assert c0 - c + km * math.log(c0 / c) == pytest.approx(vmax * 60 / 2000, rel=1e-4)
        rate = original.cell_column("metabolic_uptake_" + substrate)[0]
        assert 0 < rate < vmax
        assert rate == pytest.approx(vmax * (c + rate * 0.25 / 2000) / (km + c + rate * 0.25 / 2000), rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_voxel_supply(tmp_path, sparse, reverse):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    # 1,000 cubic microns containing 1 mM glucose = 1 fmol.
    extent = 100 if sparse else 5
    model["domain"].update(x_min=-extent, x_max=extent, y_min=-extent, y_max=extent,
                           z_min=-5, z_max=5, dx=10, dy=10, dz=10)
    env = model["microenvironment_setup"]
    env["substrates"] = env["substrates"][:1]
    env["options"] = {"track_internalized_substrates_in_each_agent": True}
    types = model["cell_definitions"]
    types[0]["custom_data"] = {"response": {"value": 0}}
    types[0]["phenotype"]["metabolism"]["uptake"] = [
        {"substrate": "glucose", "max_rate": 8, "half_saturation": 1}
    ]
    types.append(dict(deepcopy(types[0]), name="fast", ID=7))
    types[1]["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 24
    types.append(dict(deepcopy(types[0]), name="idle", ID=9))
    types[2]["phenotype"]["metabolism"]["uptake"] = []
    cells = ["1,1,0,HCT116", "2,1,0,fast", "3,1,0,idle"]
    if reverse:
        cells.reverse()
    seed_cells(model, tmp_path, cells)
    final = simulate(model, tmp_path / "run", "--capacity", "8", rules=(
        "HCT116,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n"
        "fast,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n"
    ))
    before = Snapshot(tmp_path / "run/frames/initial.json")
    assert np.all(before.cell_column("metabolic_uptake_glucose") == 0)
    order = np.argsort(final.cell_column("cell_type"))
    rates = final.cell_column("metabolic_uptake_glucose")[order]
    np.testing.assert_allclose(rates, [1, 3, 0])
    # The rules see the realized rates (1 and 3), even though the voxel is empty
    # and the cells originally requested four times as much.
    np.testing.assert_allclose(final.cell_column("response")[order], [1, 1.5, 0])
    np.testing.assert_allclose(final.cell_column("internalized_total_substrates").reshape(-1)[order],
                               rates * 0.25 * 1000)
    assert final.substrate("glucose").min() == 0
    assert np.sum(before.substrate("glucose") - final.substrate("glucose")) == pytest.approx(rates.sum() * 0.25)


@pytest.mark.gpu
@pytest.mark.parametrize("sparse", [False, True])
def test_lactate_release_uses_realized_uptake(tmp_path, sparse):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    extent = 100 if sparse else 5
    model["domain"].update(x_min=-extent, x_max=extent, y_min=-extent, y_max=extent,
                           z_min=-5, z_max=5, dx=10, dy=10, dz=10)
    env = model["microenvironment_setup"]
    glucose = env["substrates"][0]
    # Put the product first. A newly released product can feed another cell next step.
    env["substrates"] = [dict(glucose, name="lactate", units="uM", initial_condition=0), glucose]
    env["options"] = {"track_internalized_substrates_in_each_agent": True}
    types = model["cell_definitions"]
    types[0]["custom_data"] = {"response": {"value": 0}}
    # The three cells must stay in the same voxel for the second exchange.
    types[0]["phenotype"]["mechanics"] = {"cell_cell_repulsion_strength": 0, "cell_cell_adhesion_strength": 0}
    types[0]["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 8, "half_saturation": 1}],
        "glycolysis": {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1},
    }
    fast = dict(deepcopy(types[0]), name="fast", ID=1)
    fast["phenotype"]["metabolism"]["uptake"][0]["max_rate"] = 24
    fast["phenotype"]["metabolism"]["glycolysis"]["lactate_per_glucose"] = 2
    consumer = dict(deepcopy(types[0]), name="consumer", ID=2)
    consumer["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "lactate", "max_rate": 4, "half_saturation": 100}],
    }
    types.extend([fast, consumer])
    seed_cells(model, tmp_path, ["1,1,0,HCT116", "2,1,0,fast", "3,1,0,consumer"])
    result = simulate(model, tmp_path / "first", "--capacity", "8",
                      rules="fast,metabolic release of lactate,increases,custom:response,2,2,1,0\n")
    order = np.argsort(result.cell_column("cell_type"))
    np.testing.assert_array_equal(result.cell_column("position")[order, 0], [1, 2, 3])
    np.testing.assert_allclose(result.cell_column("metabolic_uptake_glucose")[order], [1, 3, 0])
    np.testing.assert_allclose(result.cell_column("metabolic_release_lactate")[order], [1, 6, 0])
    np.testing.assert_allclose(result.cell_column("metabolic_uptake_lactate"), 0)
    np.testing.assert_allclose(result.cell_column("internalized_total_substrates")[order, 0], [-250000, -1500000, 0])
    assert result.cell_column("response")[order[1]] == pytest.approx(1.5)
    assert result.substrate("lactate").sum() == pytest.approx(1750)
    assert result.substrate("glucose").min() == 0

    model["overall"]["max_time"] = 0.25
    after = simulate(model, tmp_path / "second", "--capacity", "8")
    np.testing.assert_array_equal(after.cell_column("metabolic_release_lactate"), 0)
    consumed = 4 * 1750 / (1750 + 100)
    assert after.cell_column("metabolic_uptake_lactate").sum() == pytest.approx(consumed)
    assert after.substrate("lactate").sum() == pytest.approx(1750 - consumed * 250)


@pytest.mark.gpu
def test_hypoxic_memory_scales_oxygen_uptake(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["adaptation"] = {"oxygen": "oxygen", "threshold": 0.05,
                               "induction_time": 1, "recovery_time": 2, "initial": 1}
    oxygen = next(item for item in phenotype["metabolism"]["uptake"] if item["substrate"] == "oxygen")
    oxygen["hypoxic_uptake_factor"] = 0.25
    final = simulate(model, tmp_path / "hypoxic-uptake")
    concentration = 0.2
    expected = 0.25 * 3.81 * concentration / (0.00133 + concentration)
    assert final.cell_column("metabolic_uptake_oxygen")[0] == pytest.approx(expected, rel=1e-5)
    assert final.cell_column("hypoxia_memory")[0] == pytest.approx(math.exp(-0.25 / 2))


@pytest.mark.gpu
def test_conversion_release_uses_realized_uptake_and_rule(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25)
    protocol = {"diffusion_coefficient": "0", "decay_rate": "0"}
    model["microenvironment_setup"]["substrates"] = [
        {"name": "glutamine", "units": "mM", "initial_condition": "1", "physical_parameter_set": protocol},
        {"name": "glutamate", "units": "mM", "initial_condition": "0", "physical_parameter_set": protocol},
    ]
    cell = model["cell_definitions"][0]
    cell["custom_data"] = {"response": {"value": "0"}}
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glutamine", "max_rate": 8, "half_saturation": 1}],
        "conversions": [{"substrate": "glutamine", "product": "glutamate", "yield_per_uptake": 0.5}],
    }
    final = simulate(model, tmp_path / "conversion",
                     rules="HCT116,metabolic release of glutamate,increases,custom:response,2,2,1,0\n")
    np.testing.assert_allclose(final.cell_column("metabolic_uptake_glutamine"), [4])
    np.testing.assert_allclose(final.cell_column("metabolic_release_glutamate"), [2])
    assert final.cell_column("response")[0] == pytest.approx(1.0)
    assert final.substrate("glutamine")[0] == pytest.approx(1 - 4 * 0.25 / 2000)
    assert final.substrate("glutamate")[0] == pytest.approx(2 * 0.25 / 2000)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["compact", "legacy"])
def test_conversion_restart(tmp_path, layout):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.5, dt_diffusion=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    glucose, oxygen = model["microenvironment_setup"]["substrates"]
    model["microenvironment_setup"]["substrates"].append(dict(glucose, name="lactate", initial_condition=0))
    oxygen["initial_condition"] = 0
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["adaptation"] = {"oxygen": "oxygen", "threshold": 0.05,
                               "induction_time": 1, "recovery_time": 2, "initial": 1}
    phenotype["metabolism"].pop("glycolysis", None)
    phenotype["metabolism"]["uptake"] = [
        {"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092},
    ]
    phenotype["metabolism"]["conversions"] = [
        {"substrate": "glucose", "product": "lactate", "yield_per_uptake": 0.5,
         "hypoxic_yield_per_uptake": 1.0},
    ]
    checkpoint = tmp_path / "state.pc"
    flags = ("--snapshot-format", layout)
    original = simulate(model, tmp_path / "original", *flags, "--checkpoint", checkpoint,
                        "--checkpoint-interval", "0.3")
    resumed = simulate(model, tmp_path / "resumed", *flags, "--resume", checkpoint)
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    uptake = float(original.cell_column("metabolic_uptake_glucose")[0])
    release = float(original.cell_column("metabolic_release_lactate")[0])
    assert release == pytest.approx(uptake, rel=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["compact", "legacy"])
def test_glycolysis_switch_and_restart(tmp_path, layout):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0.75, dt_diffusion=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    glucose, oxygen = model["microenvironment_setup"]["substrates"]
    model["microenvironment_setup"]["substrates"].append(dict(glucose, name="lactate", initial_condition=0))
    oxygen.update(initial_condition=0, Dirichlet_boundary_condition={"enabled": True, "value": 0})
    model["boundary_schedule"] = [{"time": 0.5, "substrate": "oxygen", "concentration": 0.2}]
    phenotype = model["cell_definitions"][0]["phenotype"]
    phenotype["adaptation"] = {"oxygen": "oxygen", "threshold": 0.05, "induction_time": 1, "recovery_time": 2}
    next(item for item in phenotype["metabolism"]["uptake"]
         if item["substrate"] == "glucose")["hypoxic_uptake_factor"] = 2
    phenotype["metabolism"]["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate",
        "lactate_per_glucose": 1, "hypoxic_lactate_per_glucose": 1.8,
    }
    checkpoint = tmp_path / "state.pc"
    flags = ("--snapshot-format", layout)
    original = simulate(model, tmp_path / "original", *flags, "--checkpoint", checkpoint,
                        "--checkpoint-interval", "0.6")
    resumed = simulate(model, tmp_path / "resumed", *flags, "--resume", checkpoint)
    np.testing.assert_array_equal(original.cells(), resumed.cells())
    np.testing.assert_array_equal(original.fields(), resumed.fields())
    concentration, lactate, memory = 1, 0, 0
    for step in range(4):
        frame = Snapshot(original.path.parent / f"output{step + 1:08d}.json")
        rate = 4.272 * (1 + memory) * concentration / (0.092 + concentration)
        released = rate * (1 + 0.8 * memory)
        concentration -= rate * 0.25 / 2000
        lactate += released * 0.25 / 2000
        memory = 1 - math.exp(-(step + 1) * 0.25) if step < 2 else memory * math.exp(-0.25 / 2)
        assert frame.cell_column("metabolic_uptake_glucose")[0] == pytest.approx(rate)
        assert frame.cell_column("metabolic_release_lactate")[0] == pytest.approx(released)
        assert frame.cell_column("hypoxia_memory")[0] == pytest.approx(memory)
        assert frame.substrate("glucose")[0] == pytest.approx(concentration)
        assert frame.substrate("lactate")[0] == pytest.approx(lactate)


@pytest.mark.gpu
@pytest.mark.parametrize("fed", [False, True])
def test_cycle_reads_actual_uptake_and_daughter_starts_at_zero(tmp_path, fed):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    # Keep a non-metabolic substrate first. The flux column and field index differ.
    glucose = model["microenvironment_setup"]["substrates"][0]
    glucose["initial_condition"] = 1 if fed else 0
    model["microenvironment_setup"]["substrates"].reverse()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"].pop()
    final = simulate(model, tmp_path / "run", "--capacity", "4",
                     rules="HCT116,metabolic uptake of glucose,increases,cycle entry,100,1,1,0\n")
    rates = final.cell_column("metabolic_uptake_glucose")
    np.testing.assert_allclose(rates, [4.272 / 1.092, 0] if fed else [0], rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("units,scale", [("mM", 1), ("uM", 1000)])
def test_replenished_nutrient_and_units(tmp_path, units, scale):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0.75
    env = model["microenvironment_setup"]
    env["options"] = {"track_internalized_substrates_in_each_agent": True}
    env["substrates"][0].update(units=units, initial_condition=scale,
                                Dirichlet_boundary_condition={"enabled": True, "value": scale})
    model["cell_definitions"][0]["phenotype"]["metabolism"]["uptake"][0]["half_saturation"] = 0.092 * scale
    final = simulate(model, tmp_path / "run")
    rate = 4.272 / 1.092
    assert final.simulation_time == 1
    assert final.substrate("glucose")[0] == pytest.approx(scale)
    assert final.cell_column("metabolic_uptake_glucose")[0] == pytest.approx(rate)
    assert final.cell_column("internalized_total_substrates")[0, 0] == pytest.approx(rate * 1000 * scale)


@pytest.mark.gpu
def test_death_and_scheduled_insertion_use_the_correct_kinetics(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0.25
    model["cell_definitions"][0]["phenotype"]["death"][0]["death_rate"] = 100
    fields = model["microenvironment_setup"]["substrates"]
    fields.append(dict(fields[0], name="lactate", initial_condition=0))
    model["cell_definitions"][0]["phenotype"]["metabolism"]["glycolysis"] = {
        "glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5}
    model["cell_definitions"].append({
        "name": "new", "ID": 1, "parent_type": "HCT116", "phenotype": {}
    })
    seed_cells(model, tmp_path, ["0,0,0,HCT116"])
    insertion = tmp_path / "insert.csv"
    insertion.write_text("x,y,z,type\n40,0,0,new\n")
    model["cell_insertions"] = [{"time": 0.25, "positions": str(insertion)}]
    final = simulate(model, tmp_path / "inserted")
    # The first cell dies after the first exchange. The second cell inherits
    # the same uptake curve and enters before the second exchange.
    after_one = 1 - (4.272 / 1.092) * 0.25 / 2000
    next_rate = 4.272 * after_one / (after_one + 0.092)
    np.testing.assert_allclose(final.cell_column("metabolic_uptake_glucose"), [0, next_rate], rtol=1e-6)
    np.testing.assert_allclose(final.cell_column("metabolic_release_lactate"), [0, 1.5 * next_rate], rtol=1e-6)
    assert final.substrate("glucose")[0] == pytest.approx(after_one - next_rate * 0.25 / 2000)


@pytest.mark.gpu
def test_transformation_does_not_apply_previous_type_flux_to_rules(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    source = model["cell_definitions"][0]
    source["custom_data"] = {"response": {"value": 0}}
    target = dict(deepcopy(source), ID=1, name="converted")
    model["cell_definitions"].append(target)
    source["phenotype"]["cell_transformations"] = {"transformation_rates": [{"name": "converted", "value": 100}]}
    seed_cells(model, tmp_path, ["0,0,0,HCT116"])
    final = simulate(model, tmp_path / "transformed",
                     rules="converted,metabolic uptake of glucose,increases,custom:response,2,1,1,0\n")
    assert final.cell_column("cell_type").tolist() == [1]
    assert final.cell_column("response").tolist() == [0]
    assert final.substrate("glucose")[0] < 1


@pytest.mark.gpu
def test_ingestion_moves_last_cells_flux_with_its_id(tmp_path):
    model = read_model(EXAMPLE)
    model["overall"]["max_time"] = 0
    eater = model["cell_definitions"][0]
    idle = dict(deepcopy(eater), ID=1, name="idle")
    idle["phenotype"]["metabolism"]["uptake"] = []
    model["cell_definitions"].append(idle)
    eater["phenotype"]["cell_interactions"] = {"live_phagocytosis_rates": [{"name": "idle", "value": 100}]}
    seed_cells(model, tmp_path, ["0,0,0,idle", "2,0,0,HCT116", "60,0,0,HCT116"])
    final = simulate(model, tmp_path / "ingestion")
    assert final.cell_column("ID").tolist() == [2, 1]
    np.testing.assert_allclose(final.cell_column("metabolic_uptake_glucose"), [4.272 / 1.092] * 2, rtol=1e-6)
