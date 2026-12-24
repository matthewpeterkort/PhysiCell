"""Projected flux columns preserve the native totals and compartment response."""

import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model


@pytest.mark.gpu
def test_selected_fluxes_preserve_totals(tmp_path):
    data = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    data["overall"].update(max_time=2.5, dt_phenotype=1)
    data["initial_conditions"]["cell_positions"]["cells"] = [{"position_um": [0, 0, 0]}]
    phenotype = data["cell_definitions"][0]["phenotype"]
    phenotype["volume"].update(total=1000, nuclear=100, fluid_change_rate=0,
                               nuclear_biomass_change_rate=0, cytoplasmic_biomass_change_rate=0)
    phenotype["intracellular_chemistry"] = dict(
        record_fluxes=True,
        species=[dict(name="N", compartment="nucleus", initial_fmol=0.001), dict(name="marker")],
        reactions=[dict(name="readout", rate=1, external=True, products={"marker": 1},
                        regulators=[dict(source="species", name="N", effect="activate",
                                         half=0.01, units="mM", hill=1)])],
    )
    rate = "chemical_rate_spheroid.readout"
    extent = "chemical_extent_spheroid.readout"
    output = data["save"]["full_data"]
    for name, columns in (("full", None), ("selected", [rate]), ("totals", [])):
        if columns is not None:
            output["flux_columns"] = columns
        path = tmp_path / f"{name}.yaml"
        write_model(data, path)
        out = tmp_path / name
        result = launch(ROOT / "project_gpu", path, "--capacity", "8", "--run-dir", out,
                        "--snapshots", "on", "--snapshot-format", "compact")
        assert result.returncode == 0, result.stderr + result.stdout
        for frame in ("initial", "output00000001", "final"):
            original = Snapshot(tmp_path / "full" / f"{frame}.json")
            actual = Snapshot(out / f"{frame}.json")
            assert actual.flux_totals() == original.flux_totals()
            if name != "totals":
                assert actual.cell_column(rate).item() == original.cell_column(rate).item()
            if columns is not None:
                assert actual.metadata["schema_version"] == 5
                assert original.metadata["cells"]["width"] - actual.metadata["cells"]["width"] == 2 - len(columns)
                with pytest.raises(KeyError):
                    actual.cell_column(extent)
    pair = actual.flux_totals()["spheroid.readout"]
    # 0.001 fmol in 100 cubic microns gives 0.01 mM, exactly half activation.
    assert pair["rate_fmol_per_min"] == pytest.approx(0.5)
    assert pair["extent_fmol"] > pair["rate_fmol_per_min"]
    output["flux_columns"] = ["chemical_rate_spheroid.typo"]
    write_model(data, path)
    invalid = launch(ROOT / "project_gpu", path, "--validate")
    assert invalid.returncode != 0 and "unrecorded flux" in invalid.stderr
