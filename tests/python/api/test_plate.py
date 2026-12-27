import physicell_api as api
import pytest
from physicell import Model


@pytest.mark.parametrize("initial", [{"initial_pn": 0}, {"initial_equilibrium": True}])
def test_plate_controls_round_trip(tmp_path, initial):
    contact = api.PlateAttachment(
        initial_gap_um=0, initially_attached=True, settling_um_per_min=2, attachment_per_min=0.5,
        detachment_per_min=0, division="inherit", death="retain",
    )
    traction = api.BasalTraction(cell_modulus_kpa=1, contractile_strain=0, ligand_half_per_um2=2,
                                 relaxation_min=1, **initial)
    spreading = api.CellSpreading(initial_area_um2=100, target_area_um2=200, relaxation_min=1,
                                  minimum_height_um=1, maximum_height_um=20, division="round",
                                  detachment="relax", traction=traction)
    model = Model.from_object(api.Model(
        plate_surface=api.PlateSurface(stiffness_kpa=0, ligand_sites_per_um2=200),
        cells={"cell": api.Cell(plate_attachment=contact, spreading=spreading)},
    ))
    path = tmp_path / "plate.yaml"
    path.write_text(model.to_yaml())
    assert Model.from_yaml(path).to_bytes() == model.to_bytes()


def test_plate_embedded_in_each_native_call(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from physicell import runner

    native = Mock()
    monkeypatch.setattr(runner, "_select_backend", lambda: native)
    monkeypatch.setattr(runner, "_read_result", lambda *_: None)
    for well in (1, 2):
        positions = api.InitialPopulation(
            enabled=True,
            defaults=api.PlateDefaults(cell_type="founder"),
            cells=[api.PlateCell(position_um=[well, 0, 0])],
        )
        model = Model(settings=api.Model(initial=positions))
        output = tmp_path / str(well)
        model.simulate(output_dir=output)
        packed = native.simulate_flatbuffer.call_args.args[0]
        assert packed == (output / "model.bin").read_bytes()
        positions = api.Model.InitFromPackedBuf(packed).initial
        assert positions.defaults.cellType == b"founder"
        assert list(positions.cells[0].positionUm) == [well, 0, 0]
    assert native.simulate_flatbuffer.call_count == 2
    assert not list(tmp_path.rglob("*.yaml"))
