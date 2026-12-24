"""A change of measure must reach both chemistry and a cell-cycle decision."""

import pytest
import yaml
from physicell import Model, Snapshot
from physicell.composition.sources import read_input
from resident_cases import ROOT, launch, read_model
from well_cases import experiment_path

SOURCE = experiment_path("compartments")


def test_invalid_measure():
    for value in (0, 1000, None):
        data = read_model(SOURCE)
        volume = data["cell_definitions"][0]["phenotype"]["volume"]
        if value is None:
            del volume["nuclear"]
        else:
            volume["nuclear"] = value
        with pytest.raises(ValueError, match="volumes"):
            Model(settings=data).validate()


@pytest.mark.gpu
def test_local_concentration_and_direction(tmp_path):
    for name, size, inward, outward, phase in (
        ("small", 100, 0, 0, 10), ("large", 200, 0, 0, 4),
        ("export", 100, 0, 1, 4), ("import", 200, 8, 0, 10),
        ("half_export", 200, 0, 1, 4), ("limited", 100, 0, 2, 4)
    ):
        data = read_model(SOURCE)
        phenotype = data["cell_definitions"][0]["phenotype"]
        phenotype["volume"]["nuclear"] = size
        reactions = phenotype["intracellular_chemistry"]["reactions"]
        reactions[0]["rate"], reactions[1]["rate"] = inward, outward
        model = Model(settings=data, input_root=ROOT)
        model.validate()
        path = tmp_path / f"{name}.yaml"
        path.write_text(model.to_yaml())
        output = tmp_path / name
        result = launch(ROOT / "project_gpu", path,
                        "--capacity", "8", "--run-dir", output, "--snapshots", "on")
        assert result.returncode == 0, result.stderr + result.stdout
        frame = Snapshot(output / "output00000001.json")
        # The same permeability moves half as much from a nucleus twice as large.
        change = min(1, inward * 100 / (1000 - size)) - min(1, outward * 100 / size)
        assert frame.cell_column("chemical_pool_N").item() == pytest.approx(0.001 * (1 + change), abs=2e-10)
        assert frame.cell_column("chemical_pool_C").item() == pytest.approx(0.001 * (1 - change), abs=2e-10)
        assert frame.cell_column("chemical_extent_cancer.export").item() == pytest.approx(0.001 * max(0, -change))
        concentration = 0.001 * 1000 / size
        assert frame.cell_column("chemical_pool_marker").item() == pytest.approx(concentration/(0.01+concentration))
        assert frame.cell_column("current_phase").item() == phase


@pytest.mark.gpu
def test_selected_fluxes_preserve_well_totals(tmp_path):
    data = read_input(SOURCE)
    data["overall"]["max_time"] = 2.5
    rate = "chemical_rate_cancer.readout"
    extent = "chemical_extent_cancer.readout"
    output = data["save"]["full_data"]
    for name, columns in (("full", None), ("selected", [rate]), ("totals", [])):
        if columns is not None:
            output["flux_columns"] = columns
        model = Model(settings=data, input_root=ROOT)
        path = tmp_path / f"{name}.yaml"
        path.write_text(model.to_yaml())
        out = tmp_path / name
        result = launch(ROOT / "project_gpu", path, "--capacity", "8", "--run-dir", out,
                        "--snapshots", "on", "--snapshot-format", "compact")
        assert result.returncode == 0, result.stderr + result.stdout
        for frame in ("initial", "output00000001", "final"):
            original = Snapshot(tmp_path / "full" / f"{frame}.json")
            actual = Snapshot(out / f"{frame}.json")
            assert actual.flux_totals() == original.flux_totals()
            assert actual.well_material_fmol() == original.well_material_fmol()
            if name != "totals":
                assert actual.cell_column(rate).item() == original.cell_column(rate).item()
            if columns is not None:
                assert original.metadata["cells"]["width"] - actual.metadata["cells"]["width"] == 6 - len(columns)
                with pytest.raises(KeyError):
                    actual.cell_column(extent)
    pair = actual.flux_totals()["cancer.readout"]
    assert pair["extent_fmol"] > pair["rate_fmol_per_min"] > 0
    output["flux_columns"] = ["chemical_rate_cancer.typo"]
    with pytest.raises(ValueError, match="unrecorded flux"):
        Model(settings=data).validate()
    path.write_text(yaml.safe_dump(data))
    invalid = launch(ROOT / "project_gpu", path, "--validate")
    assert invalid.returncode != 0 and "unrecorded flux" in invalid.stderr
