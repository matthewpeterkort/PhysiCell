"""Synthetic checks for reversible membrane exchange and native sharing."""

import os
import re

import numpy as np
import pytest
from physicell import Snapshot
from resident_cases import ROOT, launch, write_model

scipy = pytest.importorskip("scipy")

from examples.metabolism.membrane import (  # noqa: E402
    CELL_VOLUME_UM3,
    INITIAL_MM,
    MEDIUM_PER_CELL_UM3,
    MEMBRANE_KIN,
    MEMBRANE_KOUT,
    NATIVE_DURATION_MIN,
    NATIVE_WELL_MIXED_CELLS,
    UPTAKE_KM,
    UPTAKE_MAX,
    membrane_flux,
    membrane_remaining_s8,
    native_well_mixed_settings,
)


def test_s8_exchange_uses_surface_scaled_mass_transfer_coefficients():
    volume = 1200.0
    kin, kout = 83.4, 41.7
    expected = 1e-3 * volume ** (2.0 / 3.0) * (kin * 0.5 - kout * 0.25)
    assert membrane_flux(0.5, 0.25, kin, kout, volume) == pytest.approx(expected, rel=1e-12)
    # With zero consumption the reversible exchange conserves total amount.
    medium = 10.0
    equilibrium = membrane_remaining_s8(
        INITIAL_MM, 0.0, 0.5, MEMBRANE_KIN, MEMBRANE_KOUT,
        volume_um3=volume, medium_fmol_per_mM=medium, time=1e5)
    expected_equilibrium = INITIAL_MM * medium / (medium + volume * 1e-3 * MEMBRANE_KIN / MEMBRANE_KOUT)
    assert equilibrium == pytest.approx(expected_equilibrium, rel=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (ROOT / "project_gpu").is_file(), reason="build project_gpu for membrane check")
def test_native_well_mixed_membrane_sharing_matches_reference(tmp_path):
    cells = tmp_path / "cells.csv"
    cells.write_text("x,y,z,type\n" + "\n".join(["0,0,0,HCT116"] * NATIVE_WELL_MIXED_CELLS) + "\n")

    def run(name, shared, env=None):
        directory = tmp_path / name
        directory.mkdir()
        model = native_well_mixed_settings(shared=shared, folder=str(tmp_path),
                                           filename=cells.name)
        path = directory / "model.yaml"
        write_model(model, path)
        result = launch(ROOT / "project_gpu", path, "--run-dir", directory / "frames",
                        "--snapshots", "on", "--snapshot-format", "compact",
                        "--capacity", "8", env=env, timeout=120)
        assert result.returncode == 0, result.stderr[-1200:] + result.stdout[-1200:]
        return Snapshot(directory / "frames/final.json"), result

    off, _ = run("off", False)
    on_env = dict(os.environ, PHYSICELL_REPORT_STATE="1")
    on, diagnostic = run("on", True, env=on_env)
    assert float(on.simulation_time) == pytest.approx(NATIVE_DURATION_MIN)
    assert on.cell_count == NATIVE_WELL_MIXED_CELLS
    np.testing.assert_array_equal(off.cells(), on.cells())
    np.testing.assert_array_equal(off.fields(), on.fields())
    reference = membrane_remaining_s8(
        INITIAL_MM, UPTAKE_MAX, UPTAKE_KM, MEMBRANE_KIN, MEMBRANE_KOUT,
        volume_um3=CELL_VOLUME_UM3, medium_fmol_per_mM=MEDIUM_PER_CELL_UM3 * 1e-3,
        time=NATIVE_DURATION_MIN)
    predicted = float(on.substrate("glucose")[0])
    assert predicted == pytest.approx(reference, abs=5e-3)
    lines = [line for line in (diagnostic.stderr + diagnostic.stdout).splitlines()
             if "CUDA hybrid eligible" in line]
    assert lines
    match = re.search(r"eligible (\d+) leaders (\d+) comparisons (\d+) voxel_solves (\d+) shared_saved (\d+)",
                      lines[0])
    assert match
    eligible, leaders, comparisons, solves, saved = map(int, match.groups())
    assert solves > 0
    assert eligible == NATIVE_WELL_MIXED_CELLS * solves and leaders == solves
    assert saved == (NATIVE_WELL_MIXED_CELLS - 1) * solves
    assert comparisons >= 0
