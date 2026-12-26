"""Check two-cell mechanics against circular segments."""

import math

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, read_model, write_model


def by_id(frame, key):
    return frame.cell_column(key)[np.argsort(frame.cell_column("ID"))]


@pytest.mark.gpu
def test_pair_area_contact_length_and_motion(tmp_path):
    data = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    data["domain"].update(use_2D=True, z_min=-5, z_max=5, dz=10)
    data["overall"].update(max_time=0.5, dt_diffusion=0.05, dt_mechanics=0.05, dt_phenotype=0.1)
    data["plate_surface"] = dict(stiffness_kPa=6, ligand_sites_per_um2=100)
    data["initial_conditions"]["cell_positions"]["cells"] = [{"position_um": [x, 0, 0]} for x in (-6, 6)]
    cell = data["cell_definitions"][0]["phenotype"]
    cell["volume"].update(total=1000, nuclear=200, fluid_change_rate=0,
                          nuclear_biomass_change_rate=0, cytoplasmic_biomass_change_rate=0)
    cell["mechanics"].update(cell_cell_repulsion_strength=0, cell_cell_adhesion_strength=0,
                             relative_maximum_adhesion_distance=1)
    cell["plate_attachment"] = dict(initial_gap_um=0, initially_attached=True, settling_um_per_min=0,
                                    attachment_per_min=0, detachment_per_min=0, division="inherit", death="release")
    cell["spreading"] = dict(initial_area_um2=200, target_area_um2=200, relaxation_min=1,
                             minimum_height_um=5, maximum_height_um=5, division="split", detachment="round",
                             traction=dict(initial_pN=1000, cell_modulus_kPa=5, contractile_strain=0.05,
                                           ligand_half_per_um2=100, relaxation_min=2))

    def run(name):
        path, output = tmp_path / f"{name}.yaml", tmp_path / name
        write_model(data, path)
        result = launch(ROOT / "project_gpu", path, "--run-dir", output, "--snapshots", "on")
        assert result.returncode == 0, result.stderr + result.stdout
        return Snapshot(output / "initial.json"), Snapshot(output / "final.json")

    start, disabled = run("disabled")
    np.testing.assert_array_equal(by_id(disabled, "position"), by_id(start, "position"))
    law = data["finite_voronoi"] = dict(
        radius_um=10, preferred_height_um=5, area_modulus_pN_per_um3=1, perimeter_modulus_pN_per_um=0,
        preferred_shape_index=3.8, drag_pN_min_per_um=200, alignment_per_min=0, edge_propulsion_fraction=0,
    )
    initial, final = run("pair")
    r, d = float(law["radius_um"]), np.diff(by_id(initial, "position")[:, 0]).item()
    half = math.sqrt(r**2 - (d / 2)**2)
    arc = 2 * r * (math.pi - math.acos(d / (2*r)))
    area = (r * arc + d * half) / 2
    preferred = by_id(initial, "total_volume") / float(law["preferred_height_um"])
    force = (area - preferred[0]) * float(law["area_modulus_pN_per_um3"]) * 2 * half
    np.testing.assert_allclose(by_id(initial, "sheet_area_um2"), area, rtol=1e-5)
    np.testing.assert_allclose(by_id(initial, "sheet_perimeter_um"), arc + 2*half, rtol=1e-5)
    np.testing.assert_allclose(by_id(initial, "sheet_free_edge_um"), arc, rtol=1e-5)
    np.testing.assert_array_equal(by_id(initial, "sheet_neighbors"), 1)
    np.testing.assert_allclose(by_id(initial, "sheet_elastic_force_pN"), [[force, 0], [-force, 0]], rtol=1e-5)
    pos = by_id(final, "position")
    assert 0 < np.diff(pos[:, 0]).item() < d
    np.testing.assert_allclose(pos.sum(axis=0), 0, atol=1e-4)
    assert np.max(by_id(final, "sheet_area_um2")) < area
    np.testing.assert_allclose(by_id(final, "total_volume"), by_id(initial, "total_volume"))


@pytest.mark.gpu
def test_generated_plate_uses_final_position_for_equilibrium_traction(tmp_path):
    data = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    data["domain"].update(use_2D=True, z_min=-5, z_max=5, dz=10)
    data["overall"].update(max_time=0.125)
    data.pop("initial_conditions")
    data["user_parameters"]["number_of_cells"]["value"] = "64"
    data["plate_surface"] = dict(stiffness_kPa=5, ligand_sites_per_um2=100,
                                 coating_disk=dict(center_x_um=0, center_y_um=0, radius_um=80, exterior_fraction=0.25))
    cell = data["cell_definitions"][0]["phenotype"]
    cell["volume"].update(total=1000, nuclear=200)
    cell["plate_attachment"] = dict(initial_gap_um=0, initially_attached=True, settling_um_per_min=0,
                                    attachment_per_min=0, detachment_per_min=0, division="inherit", death="release")
    cell["spreading"] = dict(initial_area_um2=200, target_area_um2=200, relaxation_min=1,
                             minimum_height_um=5, maximum_height_um=5, division="split", detachment="round",
                             traction=dict(initial_pN="equilibrium", cell_modulus_kPa=5, contractile_strain=0.04,
                                           ligand_half_per_um2=100, relaxation_min=2))
    path, output = tmp_path / "generated.yaml", tmp_path / "generated"
    write_model(data, path)
    result = launch(ROOT / "project_gpu", path, "--run-dir", output, "--snapshots", "on")
    assert result.returncode == 0, result.stderr + result.stdout
    initial = Snapshot(output / "initial.json")
    distance = np.linalg.norm(by_id(initial, "position")[:, :2], axis=1)
    radius = math.sqrt(200 / math.pi)
    fraction = by_id(initial, "plate_coated_fraction")
    inside, outside = distance < 80 - radius, distance > 80 + radius
    assert inside.any() and outside.any()
    np.testing.assert_array_equal(fraction[inside], 1)
    np.testing.assert_array_equal(fraction[outside], 0.25)
    # Two equal 5 kPa moduli in series, 4% strain and half ligand occupancy.
    np.testing.assert_allclose(by_id(initial, "plate_traction_pN"), 50 * 200 * fraction, rtol=1e-5)
