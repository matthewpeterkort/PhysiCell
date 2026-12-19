"""Exercise the shared glucose pool with living and lysing cells during an oxygen switch."""

from copy import deepcopy
import subprocess

import numpy as np
import pytest
import yaml

from physicell import Snapshot

from examples.metabolism import coupled_switch as coupled

FRESH_MM = {"glucose": 0.2, "lactate": 0.0, "glutamine": 2.0, "glutamate": 0.0}


def _configure(folder, fraction, changes):
    model = coupled.build_settings("membrane")
    model["microenvironment_setup"]["substrates"][0]["initial_condition"] = 0.0
    source = deepcopy(model["cell_definitions"][0])
    source.update(name="donor", ID=7)
    phenotype = source["phenotype"]
    phenotype["death"][1].update(death_rate=100, parameters={
        "relative_rupture_volume": 1.01, "unlysed_fluid_change_rate": 10,
        "lysed_fluid_change_rate": 0.08, "nuclear_biomass_change_rate": 0,
        "cytoplasmic_biomass_change_rate": 0, "calcification_rate": 0,
    })
    phenotype["metabolism"]["membrane"][0].update(
        initial_concentration=1.0, lysis_release_fraction=fraction)
    model["cell_definitions"].append(source)
    if changes:
        model["medium_schedule"] = [
            {"action": "replace", "time": time, "substrate": name,
             "fraction": portion, "concentration": fresh}
            for time, portion in changes.items() for name, fresh in FRESH_MM.items()
        ]
    positions = folder / "cells.csv"
    positions.write_text("x,y,z,type\n-2,0,0,HCT116\n2,0,0,donor\n")
    model["initial_conditions"]["cell_positions"].update(
        folder=str(folder.resolve()), filename=positions.name)
    config = folder / "model.yaml"
    config.write_text(yaml.safe_dump(model, sort_keys=False))
    return config


def _simulate(config, run, *extra):
    args = [str(coupled.ROOT / "project_gpu"), str(config), "--run-dir", str(run),
            "--snapshots", "on", "--snapshot-format", "compact", *map(str, extra)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-500:] + result.stdout[-350:])
    return [Snapshot(p) for p in sorted(run.glob("output*.json"))]


def _pool(frame):
    return (frame.cell_column("intracellular_glucose").astype(float)
            * frame.cell_column("total_volume").astype(float) * 1e-3)


def _medium(frame, species):
    return float(frame.substrate(species)[0]) * frame.mesh.voxel_volume * 1e-3


@pytest.mark.gpu
@pytest.mark.parametrize("changes", [{}, {0.25: 0.5, 1.25: 0.125}], ids=["closed", "refreshed"])
@pytest.mark.skipif(not (coupled.ROOT / "project_gpu").is_file(), reason="build the GPU CLI")
def test_neighbor_reuses_released_glucose_once_across_restart(tmp_path, changes):
    trajectories = {}
    for fraction in (0.0, 0.5, 1.0):
        folder = tmp_path / str(fraction)
        folder.mkdir()
        config = _configure(folder, fraction, changes)
        state = folder / "after-lysis.pc"
        run = folder / "run"
        frames = _simulate(config, run, "--checkpoint", state, "--checkpoint-interval", 1.1)
        first = Snapshot(run / "initial.json")
        assert _medium(first, "glucose") == 0
        initial = _pool(first).sum()
        assert initial > 0
        added_by_medium = 0.0
        previous = first
        consumed = 0.0
        unmodeled = 0.0
        transfers = []
        history = []
        for frame in frames:
            dt = frame.simulation_time - previous.simulation_time
            assert dt == coupled.DT
            donor, = np.flatnonzero(frame.cell_column("cell_type") == 7)
            receiver, = np.flatnonzero(frame.cell_column("cell_type") == 0)
            incoming = frame.cell_column("metabolic_uptake_glucose").astype(float)
            used = frame.cell_column("metabolic_consumption_glucose").astype(float)
            assert frame.cell_column("dead")[receiver] == 0
            if previous is not first:
                assert frame.cell_column("dead")[donor] == 1
                assert incoming[donor] == used[donor] == 0.0
            consumed += used.sum() * dt
            # Signed transmembrane flux includes ordinary export. Subtract it
            # before testing the extra release caused only by lysis.
            external = _medium(frame, "glucose")
            portion = changes.get(previous.simulation_time, 0.0)
            amounts = {}
            for name, fresh in FRESH_MM.items():
                before = _medium(previous, name)
                amounts[name] = (1 - portion) * before + portion * fresh * frame.mesh.voxel_volume * 1e-3
            added_by_medium += amounts["glucose"] - _medium(previous, "glucose")
            released = external - amounts["glucose"] + incoming.sum() * dt
            for name in ("glutamine", "glutamate", "lactate"):
                direction = "uptake" if name == "glutamine" else "release"
                rates = frame.cell_column(f"metabolic_{direction}_{name}").astype(float)
                flux = rates.sum() * dt * (-1 if direction == "uptake" else 1)
                assert _medium(frame, name) == pytest.approx(amounts[name] + flux, abs=1e-5)
            if abs(released) > 1e-5:
                before, = np.flatnonzero(previous.cell_column("cell_type") == 7)
                retained = _pool(previous)[before]
                assert retained > 0 and fraction > 0
                assert released == pytest.approx(fraction * retained, abs=1e-5)
                assert _pool(frame)[donor] == 0
                # The configured unavailable portion leaves the tracked pool.
                unmodeled += retained * (1 - fraction)
                transfers.append(frame.simulation_time)
            total = external + _pool(frame).sum() + consumed + unmodeled
            assert total == pytest.approx(initial + added_by_medium, abs=2e-5)
            history.append((external, used[receiver], _medium(frame, "lactate")))
            previous = frame
        assert len(frames) == round(coupled.FINAL_TIME / coupled.DT)
        assert transfers == ([0.75] if fraction else [])
        trajectories[fraction] = np.asarray(history)
        if fraction == 0.5:
            resumed = _simulate(config, folder / "resumed", "--resume", state)
            assert [f.simulation_time for f in resumed] == [1.25, 1.5, 1.75, 2.0]
            for actual, expected in zip(resumed, frames[-len(resumed):]):
                np.testing.assert_array_equal(actual.cells(), expected.cells())
                np.testing.assert_array_equal(actual.fields(), expected.fields())

    none, half, all_released = (trajectories[f] for f in (0.0, 0.5, 1.0))
    # The three runs coincide before lysis, then release becomes available
    # to the neighbor at the next update. Its product output must respond.
    for trial in (half, all_released):
        np.testing.assert_array_equal(trial[:2], none[:2])
    assert none[2, 0] < half[2, 0] < all_released[2, 0]
    assert none[3, 1] < half[3, 1] < all_released[3, 1]
    assert none[-1, 2] < half[-1, 2] < all_released[-1, 2]
