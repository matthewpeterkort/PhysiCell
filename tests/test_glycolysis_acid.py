"""Independent and native glycolytic acid-equivalent release checks."""

import math
from pathlib import Path

import numpy as np
import pytest
from physicell import (
    Conversion,
    Glycolysis,
    Metabolism,
    MichaelisMenten,
    Model,
    Snapshot,
)
from resident_cases import ROOT, launch, read_model, write_model

from examples.metabolism.glycolysis_acid import glycolytic_acid_release


def test_acid_release_follows_explicit_stoichiometry_and_zero_source():
    result = glycolytic_acid_release(2.0, 1.5, 1.0)
    assert result.lactate_fmol_per_min == pytest.approx(3.0)
    assert result.acid_fmol_per_min == pytest.approx(3.0)
    assert result.acid_fmol_per_min == pytest.approx(result.lactate_fmol_per_min * 1.0)
    nonzero = glycolytic_acid_release(2.0, 1.5, 0.8)
    assert nonzero.acid_fmol_per_min == pytest.approx(nonzero.lactate_fmol_per_min * 0.8)
    zero = glycolytic_acid_release(0.0, 1.5, 1.0)
    assert zero.lactate_fmol_per_min == 0.0 and zero.acid_fmol_per_min == 0.0


def test_acid_release_memory_interpolation_and_limits():
    normoxia = glycolytic_acid_release(1.0, 1.65, 1.0, memory=0.0, hypoxic_lactate_per_glucose=1.88)
    hypoxia = glycolytic_acid_release(1.0, 1.65, 1.0, memory=1.0, hypoxic_lactate_per_glucose=1.88)
    middle = glycolytic_acid_release(1.0, 1.65, 1.0, memory=0.5, hypoxic_lactate_per_glucose=1.88)
    assert normoxia.lactate_yield == pytest.approx(1.65)
    assert hypoxia.lactate_yield == pytest.approx(1.88)
    assert middle.lactate_yield == pytest.approx((1.65 + 1.88) / 2)
    assert hypoxia.acid_fmol_per_min == pytest.approx(1.88)
    # Zero acid coefficient is rejected as disabled should omit the acid field.
    with pytest.raises(ValueError, match="positive"):
        glycolytic_acid_release(1.0, 1.5, 0.0)
    for kwargs in (
        {"source_glucose_flux": -1.0},
        {"lactate_per_glucose": 2.1},
        {"hypoxic_lactate_per_glucose": -0.1},
        {"memory": 1.1},
        {"acid_per_lactate": math.nan},
        {"source_glucose_flux": True},
    ):
        args = dict(source_glucose_flux=1.0, lactate_per_glucose=1.5, acid_per_lactate=1.0)
        args.update(kwargs)
        with pytest.raises(ValueError):
            glycolytic_acid_release(**args)


def test_typed_glycolysis_acid_round_trip_and_validation(tmp_path):
    model = Model.from_yaml(Path(__file__).resolve().parents[1] / "examples/metabolism/model.yaml")
    tumor = model.get_cell_type("HCT116")
    uptake = [MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)]
    pathway = Glycolysis(glucose="glucose", lactate="lactate",
                         lactate_per_glucose=1.65, acid="acid", acid_per_lactate=1.0)
    metabolism = Metabolism(uptake=uptake, glycolysis=pathway)
    tumor.configure(metabolism=metabolism)
    path = tmp_path / "glycolysis_acid.yaml"
    path.write_text(model.to_yaml())
    loaded = Model.from_yaml(path).get_cell_type("HCT116").phenotype.metabolism
    assert loaded.glycolysis == pathway
    with pytest.raises(ValueError, match="specified together"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5, acid="acid")
    with pytest.raises(ValueError, match="specified together"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5, acid_per_lactate=1.0)
    with pytest.raises(ValueError, match="must differ"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5,
                   acid="lactate", acid_per_lactate=1.0)
    with pytest.raises(ValueError, match="acid_per_lactate"):
        Glycolysis(glucose="glucose", lactate="lactate", lactate_per_glucose=1.5,
                   acid="acid", acid_per_lactate=0)
    with pytest.raises(ValueError, match="release only once"):
        Metabolism(uptake=uptake, glycolysis=pathway,
                   conversions=[Conversion(substrate="glucose", product="acid", yield_per_uptake=0.8)])
    with pytest.raises(ValueError, match="release only once"):
        Metabolism(uptake=uptake, glycolysis=pathway,
                   conversions=[Conversion(substrate="glucose", product="acid", yield_per_uptake=0.8)])


EXAMPLE = ROOT / "examples/metabolism/model.yaml"


def glycolysis_acid_model(*, acid_release=True, acid_per=1.0):
    model = read_model(EXAMPLE)
    model["overall"].update(max_time=0, dt_diffusion=0.25, dt_phenotype=0.25, dt_mechanics=0.25)
    model["save"]["full_data"]["interval"] = 0.25
    fields = model["microenvironment_setup"]["substrates"]
    fields.clear()
    for name, initial in (("glucose", 1.0), ("lactate", 0.0), ("acid", 0.0)):
        fields.append({"name": name, "units": "mM", "initial_condition": initial,
                       "physical_parameter_set": {"diffusion_coefficient": 0, "decay_rate": 0}})
    cell = model["cell_definitions"][0]
    pathway = {"glucose": "glucose", "lactate": "lactate", "lactate_per_glucose": 1.5}
    if acid_release:
        pathway.update(acid="acid", acid_per_lactate=acid_per)
    cell["phenotype"]["metabolism"] = {
        "uptake": [{"substrate": "glucose", "max_rate": 4.272, "half_saturation": 0.092}],
        "glycolysis": pathway,
    }
    return model


def simulate_glycolysis_acid(model, root):
    root.mkdir(parents=True)
    path = root / "model.yaml"
    write_model(model, path)
    frames = root / "frames"
    result = launch(ROOT / "project_gpu", path, "--run-dir", frames,
                    "--snapshots", "on", "--snapshot-format", "compact", timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(frames / "final.json")


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for glycolysis run")
def test_native_glycolysis_acid_release_matches_reference_and_budget(tmp_path):
    final = simulate_glycolysis_acid(glycolysis_acid_model(), tmp_path / "run")
    source = float(final.cell_column("metabolic_uptake_glucose")[0])
    expected = glycolytic_acid_release(source, 1.5, 1.0)
    lactate = float(final.cell_column("metabolic_release_lactate")[0])
    acid = float(final.cell_column("metabolic_release_acid")[0])
    assert lactate == pytest.approx(expected.lactate_fmol_per_min, abs=2e-5)
    assert acid == pytest.approx(expected.acid_fmol_per_min, abs=2e-5)
    assert acid == pytest.approx(lactate * 1.0, abs=2e-5)
    per = 1000.0 / float(final.mesh.voxel_volume)
    assert float(final.substrate("acid")[0]) == pytest.approx(acid * 0.25 * per, abs=1e-7)
    assert float(final.substrate("lactate")[0]) == pytest.approx(lactate * 0.25 * per, abs=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for glycolysis run")
def test_native_glycolysis_acid_feature_off_and_invalid_configuration(tmp_path):
    enabled = simulate_glycolysis_acid(glycolysis_acid_model(), tmp_path / "enabled")
    plain = simulate_glycolysis_acid(glycolysis_acid_model(acid_release=False), tmp_path / "off")
    assert not any(item["name"] == "metabolic_release_acid" for item in plain.metadata["cells"]["columns"])
    assert float(plain.substrate("acid")[0]) == 0.0
    np.testing.assert_allclose(enabled.cell_column("metabolic_release_lactate"),
                               plain.cell_column("metabolic_release_lactate"), atol=1e-6, rtol=0)
    np.testing.assert_allclose(enabled.substrate("glucose"), plain.substrate("glucose"), atol=1e-6, rtol=0)
    model = glycolysis_acid_model()
    model["cell_definitions"][0]["phenotype"]["metabolism"]["glycolysis"].pop("acid_per_lactate")
    with pytest.raises(AssertionError, match="specified together"):
        simulate_glycolysis_acid(model, tmp_path / "bad")
