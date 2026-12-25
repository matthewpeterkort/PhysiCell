import physicell_api as api
import pytest
from physicell import Model


@pytest.mark.parametrize("initial", ["0", "equilibrium"])
def test_plate_controls_round_trip(tmp_path, initial):
    contact = api.PlateAttachmentT(
        initialGapUm=0, initiallyAttached=True, settlingUmPerMin=2, attachmentPerMin=0.5,
        detachmentPerMin=0, division="inherit", death="retain",
    )
    traction = api.BasalTractionT(cellModulusKPa=1, contractileStrain=0, ligandHalfPerUm2=2,
                                 relaxationMin=1, initialPN=initial)
    spreading = api.CellSpreadingT(initialAreaUm2=100, targetAreaUm2=200, relaxationMin=1,
                                  minimumHeightUm=1, maximumHeightUm=20, division="round",
                                  detachment="relax", traction=traction)
    model = Model(settings={
        "plate_surface": api.PlateSurfaceT(stiffnessKPa=0, ligandSitesPerUm2=200),
        "cell_definitions": [{"phenotype": api.PhenotypeT(plateAttachment=contact, spreading=spreading)}],
    })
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
        positions = api.CellPositionsT(
            enabled=True,
            defaults=api.PlateDefaultsT(cellType="founder"),
            cells=[api.PlateCellT(positionUm=[well, 0, 0])],
        )
        model = Model(settings={"initial_conditions": {"cell_positions": positions}})
        output = tmp_path / str(well)
        model.simulate(output_dir=output)
        packed = native.simulate_flatbuffer.call_args.args[0]
        assert packed == (output / "model.bin").read_bytes()
        positions = api.ModelT.InitFromPackedBuf(packed).initialConditions.cellPositions
        assert positions.defaults.cellType == b"founder"
        assert list(positions.cells[0].positionUm) == [well, 0, 0]
    assert native.simulate_flatbuffer.call_count == 2
    assert not list(tmp_path.rglob("*.yaml"))
