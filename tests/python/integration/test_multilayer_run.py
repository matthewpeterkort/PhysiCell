"""Physical height, transport and imaging of the same tracked cells."""

from dataclasses import replace

import numpy as np
import pytest
from physicell import Model, Snapshot
from physicell.assay import FieldOfView
from physicell.well_observations import _frame_contacts, local_field_readings
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, values

pytestmark = pytest.mark.gpu
HERE = ROOT / "examples/flat_well"


def pair(folder, gap, *, mobility=None, repel=0, dx=8, step=1):
    settings = read_model(HERE / "spreading.yaml")
    settings["overall"].update(max_time=3 - step / 2, dt_mechanics=step, dt_diffusion=step)
    settings["well_fluid"] = dict(initial_ml=1e-6, layers=10, events=[])
    settings["initial_conditions"]["cell_positions"].update(folder=str(folder), filename="pair.csv")
    (folder / "pair.csv").write_text("x,y,z,type,plate_gap_um,plate_attached\n40,50,0,epithelial,0,1\n"
                                     f"{40+dx},50,0,epithelial,{gap},{int(gap == 0)}\n")
    p = settings["cell_definitions"][0]["phenotype"]
    p["mechanics"]["cell_cell_repulsion_strength"] = repel
    p["spreading"]["target_area_um2"] = 120
    if mobility is not None:
        p["plate_attachment"]["vertical_mobility"] = mobility
    return settings


def run(out, settings, *args):
    path = out.with_suffix(".yaml")
    write_model(settings, path)
    return simulate(path, out, *args)


def test_height_breaks_contact_before_releasing_inhibition(tmp_path):
    planar = run(tmp_path / "planar", pair(tmp_path, 25))
    with pytest.raises(KeyError):
        planar.cell_column("plate_half_height_um")
    touching = run(tmp_path / "touching", pair(tmp_path, 0, mobility=0))
    assert values(planar, "membrane_contacts") == values(touching, "membrane_contacts") == [1, 1]
    settings = pair(tmp_path, 25)
    program = Model(settings=settings, input_root=ROOT)
    cell = program.get_cell_type("epithelial")
    cell.configure(plate_attachment=replace(cell.phenotype.plate_attachment, vertical_mobility=0))
    path = tmp_path / "separated.yaml"
    path.write_text(program.to_yaml())
    separated = simulate(path, tmp_path / "separated")
    assert values(separated, "membrane_contacts") == [0, 0]
    for sample in (touching, separated):
        np.testing.assert_array_equal(_frame_contacts(sample), sample.cell_column("membrane_contacts"))
        h = 0.75 * sample.cell_column("total_volume") / sample.cell_column("plate_area_um2")
        np.testing.assert_allclose(sample.cell_column("plate_half_height_um"), h, rtol=3e-6)
        np.testing.assert_allclose(sample.cell_column("position")[:, 2], sample.cell_column("plate_gap_um") + h,
                                   rtol=3e-6)
        np.testing.assert_allclose(sample.cell_column("chemical_pool_inactive_kinase")
                                   + sample.cell_column("chemical_pool_active_kinase"), 0.001, rtol=3e-6)
    assert values(planar, "chemical_pool_active_kinase") == values(touching, "chemical_pool_active_kinase")
    assert (separated.cell_column("chemical_pool_active_kinase") >
            2 * touching.cell_column("chemical_pool_active_kinase")).all()


def test_passive_lift_requires_asymmetry_and_mobility_and_resumes(tmp_path):
    for name, gap, mobility in (("equal", 0, 1), ("pinned", 4, 0), ("free", 4, 1)):
        settings = pair(tmp_path, gap, mobility=mobility, repel=1)
        out = tmp_path / name
        final = run(out, settings, "--checkpoint", tmp_path / "state", "--checkpoint-interval", "2")
        assert values(final, "membrane_contacts") == [1, 1]
        assert min(values(final, "pressure")) > 0
        if name != "free":
            assert values(final, "plate_gap_um") == [0, gap]
    first = Snapshot(out / "output00000001.json")
    a = np.sqrt(120 / np.pi)
    b = (750 / np.pi)**(1/3)
    dz = 4 + b - 750 / 120
    overlap = 1 - np.hypot(8 / (a + b), dz / (750 / 120 + b))
    assert values(first, "plate_gap_um") == pytest.approx([0, 4 + overlap**2 * dz / np.hypot(8, dz)], abs=2e-6)
    replay = simulate(out.with_suffix(".yaml"), tmp_path / "resume", "--resume", tmp_path / "state")
    np.testing.assert_array_equal(final.cells(), replay.cells())
    refined = []
    for step in (1, 0.5, 0.25, 0.125):
        settings = pair(tmp_path, 4, mobility=1, repel=1, step=step)
        f = run(tmp_path / ("step-" + str(step).replace(".", "_")), settings)
        refined.append(values(f, "plate_gap_um")[1])
    assert min(refined) > 4 and np.ptp(refined) < 0.02
    assert abs(refined[-1] - refined[-2]) < abs(refined[0] - refined[1])


def test_optical_overlap_and_defocus_do_not_remove_cells(tmp_path):
    f = run(tmp_path / "stack", pair(tmp_path, 25, mobility=0, dx=0))
    position = f.cell_column("position")
    field = dict(x=(0, 100), y=(0, 100), name="test")
    for camera, observed in (("above", [False, True]), ("below", [True, False])):
        view = FieldOfView.read(dict(field, projection=dict(camera=camera, pixel_um=0.25,
                                                            minimum_visible_fraction=0.5)))
        np.testing.assert_array_equal(view.select(f, position), observed)
    np.testing.assert_array_equal(FieldOfView(**field, z=(0, 10)).select(f, position), [True, False])
    assert values(f, "dead") == [0, 0] and values(f, "membrane_contacts") == [0, 0]
    assert values(f, "ID") == [0, 1]


def test_membrane_exchanges_at_center_and_clips_to_liquid(tmp_path):
    settings = read_model(HERE / "column.yaml")
    settings["overall"].update(max_time=0.5, dt_diffusion=1)
    settings["well_fluid"].update(layers=4)
    settings["microenvironment_setup"]["substrates"][0]["physical_parameter_set"]["diffusion_coefficient"] = 0
    p = settings["cell_definitions"][0]["phenotype"]["plate_attachment"]
    p.update(initial_gap_um=497, initially_attached=False)
    bottom = run(tmp_path / "gap", settings)
    p["vertical_mobility"] = 0
    center = run(tmp_path / "center", settings)
    p["initial_gap_um"] = 2000
    top = run(tmp_path / "ceiling", settings)
    for f, layer in ((bottom, 0), (center, 1), (top, 3)):
        field = f.substrate("oxygen")
        assert np.flatnonzero(field < 1).tolist() == [layer]
        sampled, = local_field_readings(f, "well", np.array([True]), ["oxygen"])
        assert sampled["concentration_mM"] == field[layer]
        inventory = f.well_material_fmol()
        assert inventory["field"]["oxygen"] + inventory["intracellular"]["membrane_oxygen"] == pytest.approx(
            20000, abs=0.01)
    assert values(top, "plate_gap_um")[0] == pytest.approx(2000 - 2 * (750 / np.pi)**(1 / 3), abs=0.0005)


@pytest.mark.parametrize("bad", ("negative", "partial"))
def test_vertical_mode_validation(tmp_path, bad):
    settings = read_model(HERE / "attachment.yaml")
    settings["cell_definitions"][0]["phenotype"]["plate_attachment"]["vertical_mobility"] = -1 if bad == "negative" else 0
    with pytest.raises(ValueError, match="vertical_mobility"):
        Model(settings=settings, input_root=ROOT).validate()
    path = tmp_path / "bad.yaml"
    write_model(settings, path)
    result = launch(ROOT / "project_gpu", "--validate", path, timeout=30)
    assert result.returncode and "vertical_mobility" in (result.stderr + result.stdout)
