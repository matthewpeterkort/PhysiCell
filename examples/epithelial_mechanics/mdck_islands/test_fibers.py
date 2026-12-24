"""Independent checks on the S1 calibration inputs and observation physics."""

import json
from copy import deepcopy

import numpy as np
import pytest
from archive import read_yaml
from fiber_audit import equilibrium
from fiber_fit import records
from fiber_forces import balance
from fiber_prepare import build, controls
from scipy.sparse import csr_matrix
from traction import contractile_sites, traction_field


def test_force_scale_reaches_equilibrium_and_every_mechanical_coefficient():
    cfg = read_yaml("comparison.yaml")
    original = next(controls(read_yaml("fibers.yaml"), "fixed"))[1]
    original["mechanics"] = read_yaml("calibration/anchor.yaml")["mechanics"]
    cells = np.array([[0., 0., 150.], [18., 0., 250.], [34., 0., 200.]])
    scaled = {**original, "force_scale": 2}
    one, two = [build(cells, 20, cfg, 17, s).settings for s in (original, scaled)]
    for key in ("drag_pN_min_per_um", "area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um",
                "normal_drag_pN_min_per_um", "area_tension_pN_per_um"):
        assert two["finite_voronoi"][key] == 2*one["finite_voronoi"][key]
    for r, t in zip(one["initial_conditions"]["cell_positions"]["cells"],
                    two["initial_conditions"]["cell_positions"]["cells"], strict=True):
        assert t["motility_angle_rad"] == r["motility_angle_rad"]
        assert t["behaviors"] == r["behaviors"]
        assert t["plate_traction_pN"] == 2*r["plate_traction_pN"]
    failed = deepcopy(two)
    failed["cell_definitions"] = one["cell_definitions"]
    with pytest.raises(ValueError, match="ongoing contractile strain"):
        equilibrium(failed)


def test_balanced_pulls_load_the_gel_at_zero_resultant_and_preserve_moment():
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    x, y = np.meshgrid(np.arange(1, 401, cfg["traction_step_px"]), np.arange(1, 401, cfg["traction_step_px"]))
    center = np.array([[120., 120.]])
    capacity = np.array([10000.])
    sites, pulls = contractile_sites(center, np.array([[1., 0.]]), capacity, 10., cfg, "polar")
    np.testing.assert_allclose(pulls.sum(0), 0)
    assert np.linalg.norm(pulls, axis=1).sum() == pytest.approx(capacity[0])
    field = traction_field(sites, pulls, x, y, cfg)
    assert np.max(abs(field)) > 0
    pitch = cfg["pixel_um"]*cfg["traction_step_px"]
    assert abs(field.sum()) < 1e-9
    moment = (x*cfg["pixel_um"]*field.real).sum()*pitch**2
    assert moment == pytest.approx(-100000)
    assert abs((y*field.real).sum()) < 1e-8
    disk = dict(center_x_um=110, center_y_um=120, radius_um=5, exterior_fraction=0)
    clipped, _ = contractile_sites(center, np.array([[1., 0.]]), capacity, 10., cfg, "polar", disk)
    assert np.max(np.linalg.norm(clipped - [110, 120], axis=1)) <= 5


def test_balance_with_variable_resistance_and_common_force_scaling():
    # Two centers, d=12, r=10, shared length 16. Normal drag 300 * 16/12.
    normal = np.array([1., 0., -1., 0.])
    g = csr_matrix(400*np.outer(normal, normal))
    m = np.array([[600., -400.], [-400., 800.]])
    force, active = np.array([[55., 0.], [-55., 0.]]), np.array([[50., 20.], [0., 0.]])
    d = np.array([200., 400.])
    v, f = balance(g, force, active, d)
    np.testing.assert_allclose(v[:, 0], np.linalg.solve(m, (force+active)[:, 0]))
    np.testing.assert_allclose(v[:, 1], [.1, 0])
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-10)
    twice, reaction = balance(2*g, 2*force, 2*active, 2*d)
    np.testing.assert_allclose(twice, v)
    np.testing.assert_allclose(reaction, 2*f)
    with pytest.raises(ValueError, match="resistance"):
        balance(csr_matrix((4, 4)), force, active, np.array([np.nan, 1.]))


def test_calibration_rejects_reserved_island_before_loading_measurements(tmp_path):
    path = tmp_path/"contaminated"
    path.mkdir()
    (path/"manifest.json").write_text(json.dumps(dict(phase="fit", cases={"example": {"island": "island04"}})))
    with pytest.raises(ValueError, match="reserved"):
        records(tmp_path, path.name)


def test_registration_uses_only_the_opening_mask_and_preserves_cell_identity():
    from fiber_geometry import sheet_area
    from fiber_prepare import opening_geometry
    from fields import disk_union

    cells = np.array([[10., 0., 200.], [38., 7., 100.], [3., 15., 120.]])
    y, x = np.mgrid[:260, :240]
    mask = (x-132)**2+(y-140)**2 < 85**2
    adjusted, reach, transform = opening_geometry(cells, 12., mask, .25, "analytic")
    np.testing.assert_array_equal(adjusted[:, 2], cells[:, 2])
    np.testing.assert_allclose(np.average(adjusted[:, :2], weights=cells[:, 2], axis=0), [133*.25, 141*.25])
    np.testing.assert_allclose(np.diff(adjusted[:, :2], axis=0), np.diff(cells[:, :2], axis=0)*transform["scale"])
    assert isinstance(reach, float)
    union = disk_union(adjusted[:, :2], np.full(len(cells), np.pi*reach**2), .25)
    assert union == pytest.approx(mask.sum()*.25**2, rel=.003)
    assert sheet_area(adjusted[:, :2], reach) == pytest.approx(mask.sum()*.25**2, rel=1e-12)
    normalized, _, _ = opening_geometry(cells, 12., mask, .25, "analytic_and_volume")
    assert normalized[:, 2].sum() == pytest.approx(mask.sum()*.25**2)


def test_plate_area_cycle_keeps_mechanics_and_rejects_competing_rate():
    from fiber_forces import passive_model

    cfg = read_yaml("comparison.yaml")
    spec = next(controls(read_yaml("fibers.yaml"), "fixed"))[1]
    cells = np.array([[0., 0., 150.], [18., 0., 250.]])
    baseline = build(cells, 20, cfg, 17, spec).settings
    spec["plate_area_cycle"] = read_yaml("calibration/joint.yaml")["plate_area_cycle"]
    settings = build(cells, 20, cfg, 17, spec).settings
    assert settings["initial_conditions"] == baseline["initial_conditions"]
    assert passive_model(settings) == passive_model(baseline)
    settings["cell_rules"][0]["csv_data"] = "epithelial,volume,increases,cell-cell adhesion,1,850,4,0"
    with pytest.raises(ValueError, match="Unsupported rule"):
        passive_model(settings)
    spec["population"]["cycle_entry_per_min"] = read_yaml("controls.yaml")["division"][
        "cell_definitions.0.phenotype.cycle.phase_transition_rates.0.value"]
    with pytest.raises(ValueError, match="zero baseline"):
        build(cells, 20, cfg, 17, spec)
