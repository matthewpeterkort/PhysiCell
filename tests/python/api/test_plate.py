from dataclasses import replace
from pathlib import Path

import pytest
from physicell import Model, PlateAttachment, PlateWash
from physicell.experiments import StudySet
from physicell.lineage import Event, WellHistory
from well_cases import experiment_model

ROOT = Path(__file__).resolve().parents[3]
WELLS = ROOT / "examples/flat_well"


def test_plate_inputs_roundtrip_and_validate_names_time_and_state(tmp_path):
    model = experiment_model("attachment")
    first = model.get_cell_type("suspended")
    contact = first.phenotype.plate_attachment
    assert isinstance(contact, PlateAttachment)
    assert not contact.initially_attached
    first.configure(plate_attachment=replace(contact, settling_um_per_min=2, attachment_per_min=0.5))
    wash = PlateWash(time=2, remove_suspended=0, remove_unbound=0, remove_attached=0.5)
    path = tmp_path / "typed.yaml"
    path.write_text(Model(settings=model.settings, plate_washes=[wash], input_root=ROOT).to_yaml())
    typed = Model.from_yaml(path)
    assert typed.get_cell_type("suspended").phenotype.plate_attachment.attachment_per_min == 0.5
    assert PlateWash.read(typed.settings["plate_washes"][0]) == wash
    with pytest.raises(ValueError, match="plate gap"):
        replace(contact, initially_attached=True)
    with pytest.raises(ValueError):
        replace(wash, remove_suspended=1.01)
    with pytest.raises(ValueError, match="positive withdrawal"):
        Model(settings=model.settings, plate_washes=[replace(wash, time=1)]).validate()
    with pytest.raises(ValueError, match="track_lineage"):
        Model(settings=model.settings, track_lineage=False).validate()


def test_plate_study_assigns_one_wash_for_all_fields():
    study = StudySet.from_yaml(WELLS / "study.yaml#plate-controls").arm("fresh")
    wash = PlateWash(time=30, remove_suspended=1, remove_unbound=0.5, remove_attached=0)
    study = replace(study, protocol=replace(study.protocol, plate_washes=(wash,)))
    case = next(study.resolve())
    case.model.validate()
    assert len(case.model.settings["medium_schedule"]) == 2
    assert len(case.model.settings["plate_washes"]) == 1
    with pytest.raises(ValueError, match="matching medium"):
        replace(study.protocol, plate_washes=(replace(wash, time=31),))


def test_wash_of_a_newborn_and_a_corpse_reconciles_after_the_image():
    history = WellHistory([5, 6], [0, 0], [
        Event(1, "death_onset", 6, 0), Event(2, "division", 5, 7), Event(2, "insertion", 8),
        Event(2, "wash_loss", 6), Event(2, "wash_loss", 7), Event(2, "wash_loss", 8)])
    assert history.reconcile(2, [5, 6, 7], [0, 1, 0])["live"] == 2
    final = history.reconcile(3, [5], [0])
    assert final["live"] == final["death_onset"] == final["corpse_removal"] == 1
    assert history.total["wash_live"] == final["live_removal"] == 2
    assert history.total["wash_dead"] == 1
    assert history.life_by_key[7, 1].washed
    assert history.life_by_key[8, 0].inserted


def test_spreading_and_force_survive_configuration_and_explicit_zero():
    from physicell import BasalTraction, CellSpreading, PlateSurface, ReactionRegulator
    m = experiment_model("spreading")
    m.validate()
    original = m.get_cell_type("epithelial").phenotype.spreading
    assert isinstance(original, CellSpreading) and isinstance(original.traction, BasalTraction)
    surface = PlateSurface(stiffness_kPa=0, ligand_sites_per_um2=200)
    typed = Model(settings=m.settings, plate_surface=surface, input_root=ROOT)
    cell = typed.get_cell_type("epithelial")
    cell.configure(spreading=replace(original, traction=replace(original.traction, contractile_strain=0)))
    typed.validate()
    assert cell.phenotype.spreading.traction.contractile_strain == 0
    assert PlateSurface.read(typed.settings["plate_surface"]) == surface
    with pytest.raises(ValueError):
        replace(original, minimum_height_um=21)
    with pytest.raises(ValueError):
        replace(surface, stiffness_kPa=-1)
    with pytest.raises(ValueError, match="units"):
        ReactionRegulator(source="basal_traction", units="kPa", effect="activate", half=3, hill=2)
    cell.configure(spreading=replace(original, traction=None))
    with pytest.raises(ValueError, match="plate_surface"):
        typed.validate()
    del typed.settings["plate_surface"]
    typed.validate()


def test_equilibrium_initial_traction_roundtrips_and_rejects_other_keywords(tmp_path):
    model = experiment_model("spreading")
    cell = model.get_cell_type("epithelial")
    spreading = cell.phenotype.spreading
    load = replace(spreading.traction, initial_pN="equilibrium")
    cell.configure(spreading=replace(spreading, traction=load))
    path = tmp_path / "equilibrium.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path, input_root=ROOT)
    assert loaded.get_cell_type("epithelial").phenotype.spreading.traction == load
    with pytest.raises(ValueError):
        replace(load, initial_pN="automatic")
