"""Independent limits for the S1 measurement pipeline. No simulation required."""

import numpy as np
import pytest
from archive import read_yaml
from dissipation import strain_rate
from fields import corrected_velocity, disk_union, radial_profile, velocity_correlation, window_velocity
from force_budget import projection_limit
from motion_audit import correlate
from prepare import coating_fraction
from resolution import resolution
from stress import infer, infer_many
from traction import (
    contractile_sites,
    instantaneous_reaction,
    normal_operator,
    substrate_resultant,
    traction_field,
)


def test_translation_and_exterior_drift_on_non_square_grid():
    cfg = read_yaml("comparison.yaml")
    y, x = np.mgrid[3:300:12, 5:401:12].astype(float)
    pixel = cfg["pixel_um"]
    mask = np.hypot(x-200, y-150) < 75
    points = np.c_[x[mask], y[mask]] * pixel
    translation = np.tile([3., -4.], (len(points), 1))
    field = window_velocity(points, translation, x, y, cfg)
    measured, _ = corrected_velocity((mask*(3-4j) + 1+2j) / pixel, mask, cfg)
    np.testing.assert_allclose(field[mask], measured[mask], atol=1e-12)
    assert np.isnan(field[0, 0])


def test_windowed_image_tracking_recovers_signed_translation():
    cfg = read_yaml("comparison.yaml")
    n = cfg["motion_window_px"]
    y, x = np.mgrid[:n, :n]
    first = np.random.default_rng(42).normal(size=(n, n))
    second = np.roll(first, (-3, 4), axis=(0, 1))
    value = correlate(first, second, y[None], x[None], n)
    assert value[0] == pytest.approx(4-3j, abs=.05)


def test_masked_pair_correlation_matches_direct_sum():
    rng = np.random.default_rng(19)
    velocity = rng.normal(size=(8, 11)) + 1j*rng.normal(size=(8, 11))
    mask = rng.random(velocity.shape) > .6
    bins = [0, 2, 5, 7, 12]
    points = np.argwhere(mask)
    i, j = np.triu_indices(len(points), 1)
    d = np.linalg.norm(points[i] - points[j], axis=1)
    v = np.stack([velocity.real[mask], velocity.imag[mask]], axis=1)
    dot = (v[i]*v[j]).sum(axis=1)
    expected = [dot[(d>=a) & (d<b)].mean() / np.mean(np.sum(v*v, axis=1)) for a, b in zip(bins, bins[1:])]
    np.testing.assert_allclose(velocity_correlation(velocity, mask, 1., bins), expected, atol=1e-12)


def test_circle_union_overlapping_and_disconnected():
    positions = np.array([[0, 0], [1, 0], [4, 0]])
    overlap = 2*np.pi/3 - np.sqrt(3)/2
    assert disk_union(positions, np.full(3, np.pi), .002) == pytest.approx(3*np.pi-overlap, rel=.001)


def test_pole_budget_force_moment_and_edge_sign():
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    y, x = np.mgrid[1:400:8, 1:400:8].astype(float)
    pitch = cfg["pixel_um"] * cfg["traction_step_px"]
    centers = np.array([[108., 133.], [148., 133.]])
    force = np.array([[100., 0.], [-100., 0.]])
    field = traction_field(centers, force, x, y, cfg)
    assert abs(field.sum()*pitch**2) < 1e-9
    moment = ((x*field.real + y*field.imag) * cfg["pixel_um"]).sum()*pitch**2
    assert moment == pytest.approx(-4000)
    profile = radial_profile(field, x, y, np.ones(x.shape, bool), cfg, vector=True)
    assert np.nanmin(profile) < 0
    for mode in ("ring", "polar"):
        load = np.array([100., 75.])
        sites, pulls = contractile_sites(centers, force, load, 25., cfg, mode)
        np.testing.assert_allclose(pulls.sum(axis=0), 0, atol=1e-10)
        assert np.linalg.norm(pulls, axis=1).sum() == pytest.approx(load.sum())
        assert (sites[:, 0]*pulls[:, 1]-sites[:, 1]*pulls[:, 0]).sum() == pytest.approx(0., abs=1e-10)


def test_signed_strain_has_no_rigid_rotation_or_expansion():
    y, x = np.mgrid[:15, :17]
    mask = np.ones(x.shape, bool)
    for k in (1, 2):
        np.testing.assert_allclose(strain_rate((x+1j*y)*(3+2j), mask, 1, k), 0)
        np.testing.assert_allclose(strain_rate(2*x-1j*y+4*y, mask, 1, k), 3+4j)


def test_grouped_stresses_match_individual_solutions():
    cfg = read_yaml("comparison.yaml")
    y, x = np.mgrid[:27, :28]
    mask = (x-13)**2 + (y-12)**2 < 8**2
    t = mask * (13-x+1j*(12-y))
    fields = [t, 1j*t, np.zeros_like(t)]
    grouped = infer_many(mask, fields, cfg)
    for field, tensor in zip(fields, grouped, strict=True):
        np.testing.assert_allclose(tensor, infer(mask, field, cfg), atol=1e-9)
    np.testing.assert_array_equal(grouped[-1], 0)


def test_partial_circle_coating_limits():
    disk = dict(center_x_um=-7, center_y_um=2, radius_um=1, exterior_fraction=.25)
    cells = np.array([[-7, 2, np.pi], [-6, 2, np.pi], [-7, 2, 4*np.pi], [-9, 2, np.pi]])
    lens = (2*np.pi/3-np.sqrt(3)/2)/np.pi
    np.testing.assert_allclose(coating_fraction(cells, disk), .25+.75*np.array([1, lens, .25, 0]))


def test_balanced_force_bound_including_out_of_frame_support():
    cfg = {**read_yaml("comparison.yaml"), **read_yaml("measurement.yaml")}
    pitch = cfg["pixel_um"] * cfg["traction_step_px"]
    y, x = np.mgrid[1:400:8, 1:400:8].astype(float)
    locations = np.array([[.3, 2.2], [14.2, 15.7], [30.5, 29.4], [50.1, 39.5]])
    budget = np.array([10., 100., 35., 45.])
    rng = np.random.default_rng(287)
    for reach in (0.1, 2., 3.6):
        probe = rng.normal(size=x.shape) + 1j*rng.normal(size=x.shape)
        bound = projection_limit(probe, locations, reach, budget, cfg)
        assert bound > 0
        for _ in range(6):
            angles = rng.random(len(locations))*2*np.pi
            unit = np.c_[np.cos(angles), np.sin(angles)]
            f = unit*budget[:, None]/2
            points = np.vstack([locations+unit*reach, locations-unit*reach])*pitch+cfg["pixel_um"]
            field = traction_field(points, np.vstack([f, -f]), x, y, cfg)
            work = abs((field*probe.conj()).real.sum()*pitch**2)
            assert work <= bound + 1e-9


def test_zero_contrast_is_unresolved_even_when_perfectly_predicted():
    arms = np.arange(4.)[:, None] + np.arange(3.)[None, :]
    blind = resolution(np.stack([arms, arms]))
    assert not blind["resolved"] and blind["zero_contrast"] == "unresolved"
    distinct = resolution(np.stack([arms, arms+20]))
    assert distinct["resolved"] and distinct["zero_contrast"] == "failed"


def test_relative_drag_allows_rigid_motion_and_conserves_torque():
    points = np.array([[-8, -4], [2, -7], [1, 4], [12, 0], [35, 32]], dtype=float)
    law = dict(normal_drag_pN_min_per_um=900, radius_um=10, drag_pN_min_per_um=200)
    graph = normal_operator(points, 10., 900.)
    rotation = np.c_[-points[:, 1], points[:, 0]]
    np.testing.assert_allclose(graph @ rotation.ravel(), 0, atol=1e-9)
    np.testing.assert_allclose(graph @ np.ones(points.size), 0, atol=1e-9)
    np.testing.assert_allclose((graph-graph.T).toarray(), 0, atol=1e-9)
    assert np.min(np.linalg.eigvalsh(graph.toarray())) >= -1e-9
    seed = np.random.default_rng(991)
    force, drive = seed.normal(size=(2, *points.shape))
    result = instantaneous_reaction(points, force, drive, law)
    delta = result-force
    np.testing.assert_allclose(delta.sum(axis=0), 0, atol=1e-10)
    assert abs((rotation*delta).sum()) < 1e-10
    assert np.sum(delta*(result+drive)) < 0


def test_clipped_face_length_for_an_isolated_pair():
    # Additional points determine the hull but cannot intersect the left pair.
    p = np.array([[-6., 0], [6, 0], [38, 1], [-3, 39]])
    matrix = normal_operator(p, 10., 120.).toarray()
    difference = np.zeros(p.size)
    difference[0], difference[2] = 1, -1
    np.testing.assert_allclose(matrix, (120*16/12)*np.outer(difference, difference))


def test_pair_attraction_between_contact_and_reach_is_internal():
    settings = read_yaml("baseline.yaml")
    settings["finite_voronoi"] = read_yaml("sheet.yaml")["finite_voronoi"]
    positions = np.array([[0., 0.], [11., 0.]])
    radii = np.array([4., 6.])
    elastic = np.zeros_like(positions)
    force = substrate_resultant(positions, radii, elastic, settings, None)
    expected = 5000*.4*(1-11/12.5)**2
    np.testing.assert_allclose(force, [[expected, 0.], [-expected, 0.]])


def test_clipping_poles_to_coating_preserves_balance():
    cfg = read_yaml("measurement.yaml")
    disk = dict(center_x_um=0, center_y_um=0, radius_um=10, exterior_fraction=0)
    p = np.array([[11., 0], [30., 0]])
    sites, pulls = contractile_sites(p, np.array([[1., 0.], [1., 0.]]), np.array([40., 70.]),
                                    5, cfg, "polar", disk)
    np.testing.assert_allclose(sites[:, 0], [10, 6])
    np.testing.assert_allclose(pulls.sum(axis=0), 0, atol=1e-12)
    assert np.linalg.norm(pulls, axis=1).sum() == pytest.approx(40)
