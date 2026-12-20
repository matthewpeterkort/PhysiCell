"""Support-footprint reference checks and native CUDA mesh-defect regression."""


import numpy as np
import pytest
from metabolism_checks import support_exchange as support
from physicell import Metabolism, MichaelisMenten

# Spherical reference for a single 2494 um^3 support; used only as a sanity
# comparison because the native footprint is an equal-volume clipped cube.


def _metabolism(support_footprint: bool):
    return Metabolism(
        uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
        support_footprint=support_footprint)


def test_typed_support_footprint_setting():
    disabled = _metabolism(False)
    enabled = _metabolism(True)
    assert disabled.support_footprint is False
    assert enabled._settings()["support_footprint"] is True
    with pytest.raises(TypeError):
        Metabolism(support_footprint=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        Metabolism(
            uptake=[MichaelisMenten(substrate="glucose", max_rate=4.272, half_saturation=0.092)],
            support_footprint=True, share_voxel_response=True)


def test_support_reference_limiting_checks_and_approach_comparison():
    comparison = support.approach_comparison()
    assert comparison["20.0"]["cube_overlap"]["voxels"] == 1
    assert comparison["5.0"]["cube_overlap"]["voxels"] < comparison["5.0"]["gaussian_center_quadrature"]["voxels"]
    assert comparison["2.5"]["cube_overlap"]["effective_volume_um3"] < comparison["5.0"]["cube_overlap"]["effective_volume_um3"]
    volumes = np.full((2, 1, 1), 1000.0)
    concentrations = np.zeros((2, 1, 1))
    concentrations[1] = 0.8
    rich_only = support.SupportWeights(((1, 0, 0),), (1.0,), 1000.0)
    _, rich_flux, _ = support.conservative_support_step(concentrations, volumes, [rich_only], [0.32], 0.25)
    realized = []
    for depleted_weight in (0.1, 0.01, 0.001, 0.0):
        cell = support.SupportWeights(((0, 0, 0), (1, 0, 0)),
                                      (depleted_weight, 1.0 - depleted_weight), 1000.0)
        _, flux, residual = support.conservative_support_step(
            concentrations, volumes, [cell], [0.32], 0.25)
        assert residual == pytest.approx(0.0, abs=1e-12)
        realized.append(flux[0])
    assert realized[-1] == pytest.approx(rich_flux[0])
    assert realized[0] <= realized[1] <= realized[2] <= realized[-1]
    assert abs(realized[2] - realized[-1]) < 0.001
    shared = support.SupportWeights(((0, 0, 0), (1, 0, 0)), (0.5, 0.5), 1000.0)
    concentrations[:] = 0.2
    new_alone, flux_alone, _ = support.conservative_support_step(
        concentrations, volumes, [shared], [1.0], 0.25)
    new_neighbor, flux_neighbor, _ = support.conservative_support_step(
        concentrations, volumes, [shared, shared], [1.0, 0.0], 0.25)
    assert flux_neighbor[0] == pytest.approx(flux_alone[0])
    assert flux_neighbor[1] == 0.0
    np.testing.assert_allclose(new_alone, new_neighbor)
    scarce_new, scarce_flux, scarce_residual = support.conservative_support_step(
        np.full((2, 1, 1), 0.02), volumes, [shared, shared], [3.0, 3.0], 0.25)
    assert scarce_flux[0] == pytest.approx(scarce_flux[1])
    assert np.all(scarce_new >= 0.0)
    assert scarce_residual == pytest.approx(0.0, abs=1e-12)
