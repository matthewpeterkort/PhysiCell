from dataclasses import replace

import pytest
from physicell import BasalTraction, CellSpreading, CellType, Domain, Model, PlateAttachment, PlateSurface


@pytest.mark.parametrize("initial", [0, "equilibrium"])
def test_spreading_and_force_survive_configuration_and_explicit_zero(tmp_path, initial):
    contact = PlateAttachment(
        initial_gap_um=0, initially_attached=True, settling_um_per_min=2, attachment_per_min=0.5,
        detachment_per_min=0, division="inherit", death="retain",
    )
    traction = BasalTraction(cell_modulus_kPa=1, contractile_strain=0, ligand_half_per_um2=2,
                             relaxation_min=1, initial_pN=initial)
    spreading = CellSpreading(initial_area_um2=100, target_area_um2=200, relaxation_min=1,
                              minimum_height_um=1, maximum_height_um=20, division="round",
                              detachment="relax", traction=traction)
    surface = PlateSurface(stiffness_kPa=0, ligand_sites_per_um2=200)
    model = Model(domain=Domain(use_2d=True), cell_types=[CellType(name="cell", id=0)],
                  plate_surface=surface)
    cell = model.get_cell_type("cell")
    cell.configure(plate_attachment=contact, spreading=spreading)
    path = tmp_path / "plate.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path)
    phenotype = loaded.get_cell_type("cell").phenotype
    assert phenotype.plate_attachment == contact
    assert phenotype.spreading == spreading
    assert PlateSurface.read(loaded.settings["plate_surface"]) == surface
    with pytest.raises(ValueError, match="plate gap"):
        replace(contact, initial_gap_um=1)
    with pytest.raises(ValueError):
        replace(traction, initial_pN="automatic")
    with pytest.raises(ValueError):
        replace(surface, stiffness_kPa=-1)
    cell.configure(spreading=replace(spreading, traction=None))
    with pytest.raises(ValueError, match="plate_surface"):
        model.validate()


def test_plate_embedded_in_each_native_call(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from physicell import CellPlate, InitialConditions, runner
    from physicell_api import ModelT

    native = Mock()
    monkeypatch.setattr(runner, "_select_backend", lambda: native)
    monkeypatch.setattr(runner, "_read_result", lambda *_: None)
    for well in (1, 2):
        plate = CellPlate(defaults={"cell_type": "founder"}, cells=[{"position_um": [well, 0, 0]}])
        model = Model(initial_conditions=InitialConditions(positions=plate))
        output = tmp_path / str(well)
        model.simulate(output_dir=output)
        packed = native.simulate_flatbuffer.call_args.args[0]
        assert packed == (output / "model.bin").read_bytes()
        positions = ModelT.InitFromPackedBuf(packed).initialConditions.cellPositions
        assert positions.defaults.cellType == b"founder"
        assert list(positions.cells[0].positionUm) == [well, 0, 0]
    assert native.simulate_flatbuffer.call_count == 2
    native.simulate.assert_not_called()
    assert not list(tmp_path.rglob("*.yaml"))
