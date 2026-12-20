"""Native 3D mobile/dividing integration and restart checks for hybrid responses."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from physicell import Snapshot

from examples.metabolism import hybrid_3d as hybrid


def frames(directory: Path) -> list[Snapshot]:
    return [Snapshot(path) for path in hybrid.snapshot_paths(directory)]


@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for 3D run")
def test_native_hybrid_3d_dynamic_mobile_dividing_integration(tmp_path):
    cells_folder = tmp_path / "cells"
    cells_folder.mkdir()
    (cells_folder / "cells.csv").write_text(hybrid.CELLS_TEXT)
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    disabled_dir = tmp_path / "disabled"
    shared_dir = tmp_path / "shared"
    ablation_dir = tmp_path / "no-volume-feedback"
    processes = {}
    memory_dir = tmp_path / "no-hypoxia-response"
    for directory, options in ((disabled_dir, dict(shared=False)),
                               (shared_dir, dict(shared=True)),
                               (ablation_dir, dict(shared=True, volume_feedback=False)),
                               (memory_dir, dict(shared=True, memory=False))):
        process = hybrid.run_native(directory, cells_folder=cells_folder,
                                    env=env if directory == shared_dir else None, **options)
        assert process.returncode == 0, process.stderr[-1200:] + process.stdout[-1200:]
        processes[directory] = process

    disabled = frames(disabled_dir)
    shared = frames(shared_dir)
    ablated = frames(ablation_dir)
    assert len(disabled) == len(shared) == len(ablated) == 8
    for off, on in zip(disabled, shared):
        np.testing.assert_array_equal(off.cell_column("ID"), on.cell_column("ID"))
        np.testing.assert_array_equal(off.cells(), on.cells())
        np.testing.assert_array_equal(off.fields(), on.fields())

    # Opt-in sharing must actually engage on the GPU.
    process = processes[shared_dir]
    text = process.stderr + process.stdout
    hybrid_stats = re.search(r"CUDA hybrid eligible (\d+) leaders (\d+) comparisons (\d+) "
                             r"voxel_solves (\d+) shared_saved (\d+)", text)
    buffer_stats = re.search(r"CUDA buffer_shared voxel_solves (\d+) cells (\d+) cleared (\d+)", text)
    assert hybrid_stats and buffer_stats, text[-2000:]
    eligible, leaders, comparisons, solves, saved = map(int, hybrid_stats.groups())
    buf_solves, buf_cells, cleared = map(int, buffer_stats.groups())
    assert eligible > 0 and leaders < eligible and saved > 0 and comparisons > 0 and solves > 0
    assert buf_solves > 0 and buf_cells > buf_solves

    # Mesh-bounded stable-ID readout separates genuine in-domain voxel crossings
    # from mesh exits; crosses retain identity/history and memory recovers.
    transitions = hybrid.mesh_transition_events(shared)
    crossings = transitions["crossings_by_id"]
    assert len(crossings) == 27 and len({event["ID"] for event in crossings}) == 14
    assert len(transitions["exits_by_id"]) == 10 and len(transitions["reentries_by_id"]) == 0
    by_time = {float(frame.simulation_time): frame for frame in shared}
    for event in crossings:
        before = by_time[event["time_before_min"]]
        after = by_time[event["time_after_min"]]
        row_before = int(np.flatnonzero(before.cell_column("ID") == event["ID"])[0])
        row_after = int(np.flatnonzero(after.cell_column("ID") == event["ID"])[0])
        assert hybrid.in_mesh(before, before.cell_column("position")[row_before])
        assert hybrid.in_mesh(after, after.cell_column("position")[row_after])
        if event["time_before_min"] == 1.0 and event["ID"] == 2:
            assert float(after.cell_column("hypoxia_memory")[row_after]) > 0
            assert float(after.cell_column("intracellular_glucose")[row_after]) > 0
            assert float(after.cell_column("total_volume")[row_after]) > 0
            assert float(after.cell_column("hypoxia_memory")[row_after]) < \
                float(before.cell_column("hypoxia_memory")[row_before])
    assert crossings and all(hybrid.in_mesh(by_time[event["time_after_min"]],
                          by_time[event["time_after_min"]].cell_column("position")[
                              int(np.flatnonzero(by_time[event["time_after_min"]].cell_column("ID") == event["ID"])[0])])
                          for event in crossings)
    with pytest.raises(ValueError, match="outside"):
        hybrid.voxel_coordinates(shared[0], [1000.0, 0.0, 0.0])

    counts = [frame.cell_count for frame in shared]
    assert counts[0] == 4 and counts[-1] > counts[0] and all(b >= a for a, b in zip(counts, counts[1:]))
    lineage = shared[-1].lineage
    assert int(np.max(lineage["generation"])) >= 1
    assert np.any(lineage["parent"] != np.uint64(2**64 - 1))

    # Oxygen boundary switch and hypoxia-memory recovery.
    for frame in shared:
        oxygen = np.asarray(frame.substrate("oxygen"), dtype=float)
        if float(frame.simulation_time) <= 1.0:
            assert oxygen.max() <= 0.0201
        else:
            assert oxygen.max() >= 0.199
    low = next(frame for frame in shared if float(frame.simulation_time) == 0.25)
    switch = next(frame for frame in shared if float(frame.simulation_time) == 1.0)
    after_switch = next(frame for frame in shared if float(frame.simulation_time) == 1.25)
    assert float(switch.cell_column("hypoxia_memory").max()) > float(low.cell_column("hypoxia_memory").max())
    common = {}
    for row, cell_id in enumerate(switch.cell_column("ID")):
        common[int(cell_id)] = float(switch.cell_column("hypoxia_memory")[row])
    recovered = 0
    for row, cell_id in enumerate(after_switch.cell_column("ID")):
        if int(cell_id) in common:
            if float(after_switch.cell_column("hypoxia_memory")[row]) < common[int(cell_id)] - 1e-3:
                recovered += 1
    assert recovered > 0

    # Conservation across 3D diffusion, division, and the glucose medium event.
    scale = shared[0].mesh.voxel_volume / 1000.0
    voxels = shared[0].fields().shape[0]
    dt = hybrid.coupled.DT
    initial_field = 0.5 * voxels * scale
    at_event = next(frame for frame in shared if float(frame.simulation_time) == 1.25)
    event_field = float(np.sum(at_event.substrate("glucose"))) * scale
    event_added = 0.5 * (0.5 * voxels * scale - event_field)
    assert event_added > 0
    cumulative_acid = 0.0
    cumulative_consumption = 0.0
    for frame in shared:
        cumulative_acid += float(np.sum(frame.cell_column("metabolic_release_acid"))) * dt
        acid_amount = float(np.sum(frame.substrate("acid"))) * scale
        assert acid_amount == pytest.approx(cumulative_acid, abs=1e-4)
        cumulative_consumption += float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
        field_amount = float(np.sum(frame.substrate("glucose"))) * scale
        pool_amount = float(np.sum(
            np.asarray(frame.cell_column("intracellular_glucose"), dtype=float) *
            np.asarray(frame.cell_column("total_volume"), dtype=float) * 1e-3))
        event_total = event_added if float(frame.simulation_time) >= 1.5 else 0.0
        assert (field_amount + pool_amount + cumulative_consumption) == pytest.approx(
            initial_field + event_total, abs=1e-4)

    # Volume feedback ablation removes the growth-linked uptake/medium response.
    growth = shared[-1]
    no_growth = ablated[-1]
    assert float(growth.cell_column("total_volume").max()) > float(no_growth.cell_column("total_volume").max()) + 500
    assert float(np.max(np.abs(growth.substrate("glucose") - no_growth.substrate("glucose")))) > 0.05
    assert float(np.max(np.abs(growth.cell_column("metabolic_consumption_glucose") -
                               no_growth.cell_column("metabolic_consumption_glucose")))) > 0.1
    no_memory = frames(memory_dir)[-1]
    assert float(np.sum(growth.substrate("glucose"))) * 8.0 != pytest.approx(
        float(np.sum(no_memory.substrate("glucose"))) * 8.0, abs=0.1)


@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for 3D restart")
def test_native_hybrid_3d_restart_preserves_crossing_division_and_events(tmp_path):
    cells_folder = tmp_path / "cells"
    cells_folder.mkdir()
    (cells_folder / "cells.csv").write_text(hybrid.CELLS_TEXT)
    state = tmp_path / "hybrid-3d.pc"
    original_dir = tmp_path / "original"
    resumed_dir = tmp_path / "resumed"
    first = hybrid.run_native(original_dir, cells_folder=cells_folder, shared=True,
                              checkpoint=state, checkpoint_interval=1.1)
    assert first.returncode == 0, first.stderr[-1200:] + first.stdout[-1200:]
    assert state.stat().st_size > 0
    second = hybrid.run_native(resumed_dir, cells_folder=cells_folder, shared=True, resume=state)
    assert second.returncode == 0, second.stderr[-1200:] + second.stdout[-1200:]
    original = {path.name: Snapshot(path) for path in hybrid.snapshot_paths(original_dir)}
    resumed = {path.name: Snapshot(path) for path in hybrid.snapshot_paths(resumed_dir)}
    assert resumed and max(float(frame.simulation_time) for frame in resumed.values()) == pytest.approx(2.0)
    assert any(float(frame.simulation_time) > 1.0 for frame in resumed.values())
    assert any(frame.cell_count > original[next(iter(original))].cell_count for frame in resumed.values())
    for name, frame in resumed.items():
        assert name in original
        np.testing.assert_array_equal(frame.cells(), original[name].cells())
        np.testing.assert_array_equal(frame.fields(), original[name].fields())


def _gate_frames(directory: Path) -> list[Snapshot]:
    return [Snapshot(path) for path in hybrid.snapshot_paths(directory)]


def _glucose_amount(frame: Snapshot) -> float:
    return float(np.sum(frame.substrate("glucose"))) * frame.mesh.voxel_volume / 1000.0


def _budget(frames: list[Snapshot], *, restored: bool) -> None:
    scale = frames[0].mesh.voxel_volume / 1000.0
    voxels = frames[0].fields().shape[0]
    dt = hybrid.coupled.DT
    initial = hybrid.FEEDBACK_SCARCITY_GLUCOSE_MM * voxels * scale
    before = next(frame for frame in frames if float(frame.simulation_time) == hybrid.FEEDBACK_RESTORATION_TIME_MIN)
    event_added = (hybrid.FEEDBACK_RESTORED_GLUCOSE_MM * voxels * scale -
                   float(np.sum(before.substrate("glucose"))) * scale) if restored else 0.0
    cumulative_consumption = 0.0
    cumulative_acid = 0.0
    for frame in frames:
        cumulative_consumption += float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
        cumulative_acid += float(np.sum(frame.cell_column("metabolic_release_acid"))) * dt
        field = _glucose_amount(frame)
        pool = float(np.sum(
            np.asarray(frame.cell_column("intracellular_glucose"), dtype=float) *
            np.asarray(frame.cell_column("total_volume"), dtype=float) * 1e-3))
        event_total = event_added if restored and float(frame.simulation_time) >= \
            hybrid.FEEDBACK_RESTORATION_TIME_MIN + dt else 0.0
        assert (field + pool + cumulative_consumption) == pytest.approx(
            initial + event_total, abs=2e-4)
        acid_amount = float(np.sum(frame.substrate("acid"))) * scale
        assert acid_amount == pytest.approx(cumulative_acid, abs=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for feedback run")
def test_native_hybrid_3d_biomass_gate_nutrient_restoration_feedback(tmp_path):
    cells_folder = tmp_path / "cells"
    cells_folder.mkdir()
    (cells_folder / "cells.csv").write_text(hybrid.FEEDBACK_CELLS_TEXT)
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    arms = {
        "gate": dict(shared=True, biomass_gate=True, volume_feedback=True, restoration=True),
        "gate_shared_off": dict(shared=False, biomass_gate=True, volume_feedback=True, restoration=True),
        "no_gate": dict(shared=True, biomass_gate=False, volume_feedback=True, restoration=True),
        "gate_no_restore": dict(shared=True, biomass_gate=True, volume_feedback=True, restoration=False),
        "gate_constant_volume": dict(shared=True, biomass_gate=True, volume_feedback=False, restoration=True),
        "no_gate_constant_volume": dict(shared=True, biomass_gate=False, volume_feedback=False, restoration=True),
    }
    frames = {}
    processes = {}
    for name, options in arms.items():
        directory = tmp_path / name
        process = hybrid.run_native(
            directory, scenario="feedback", cells_folder=cells_folder,
            capacity=hybrid.FEEDBACK_CAPACITY, env=env if name == "gate" else None, **options)
        assert process.returncode == 0, process.stderr[-1500:] + process.stdout[-1500:]
        processes[name] = process
        frames[name] = _gate_frames(directory)
    for name, series in frames.items():
        assert len(series) == 15
        assert float(series[-1].simulation_time) == pytest.approx(hybrid.FEEDBACK_FINAL_TIME_MIN)
        assert all(frame.cell_count >= 5 for frame in series)

    shared = frames["gate"]
    shared_off = frames["gate_shared_off"]
    for on, off in zip(shared, shared_off):
        np.testing.assert_array_equal(on.cell_column("ID"), off.cell_column("ID"))
        np.testing.assert_array_equal(on.cells(), off.cells())
        np.testing.assert_array_equal(on.fields(), off.fields())
    text = processes["gate"].stderr + processes["gate"].stdout
    hybrid_stats = re.search(r"CUDA hybrid eligible (\d+) leaders (\d+) comparisons (\d+) "
                             r"voxel_solves (\d+) shared_saved (\d+)", text)
    buffer_stats = re.search(r"CUDA buffer_shared voxel_solves (\d+) cells (\d+) cleared (\d+)", text)
    assert hybrid_stats and buffer_stats, text[-2000:]
    eligible, leaders, comparisons, solves, saved = map(int, hybrid_stats.groups())
    buf_solves, buf_cells, cleared = map(int, buffer_stats.groups())
    assert eligible > 0 and leaders < eligible and saved > 0 and comparisons > 0 and solves > 0
    assert buf_solves > 0 and buf_cells > buf_solves

    # Restored gate and continuously scarce gate are identical until the scheduled
    # restoration; before it, both see the same O2 switch, RNG and elapsed time.
    scarce = frames["gate_no_restore"]
    for restored_frame, scarce_frame in zip(shared, scarce):
        if float(restored_frame.simulation_time) <= hybrid.FEEDBACK_RESTORATION_TIME_MIN:
            np.testing.assert_array_equal(restored_frame.cells(), scarce_frame.cells())
            np.testing.assert_array_equal(restored_frame.fields(), scarce_frame.fields())
    assert all(frame.cell_count == 5 for frame in scarce)
    assert all(float(np.sum(frame.cell_column("biomass_produced"))) == 0 for frame in scarce)
    assert _glucose_amount(shared[-1]) > _glucose_amount(scarce[-1]) + 100
    assert all(float(frame.substrate("glucose").max()) <= 0.0021 for frame in scarce)

    # Glucose scarcity/restoration and biomass response before any new division.
    by_time = {float(frame.simulation_time): frame for frame in shared}
    assert float(by_time[2.0].substrate("glucose").max()) <= 0.0021
    assert float(by_time[2.25].substrate("glucose").max()) >= 0.7
    assert float(np.sum(by_time[2.0].cell_column("biomass_produced"))) == 0
    assert float(np.sum(by_time[2.25].cell_column("biomass_produced"))) > 0
    assert float(np.sum(by_time[2.5].cell_column("biomass_produced"))) > 0
    first_new_time = None
    previous = set()
    for frame in shared:
        ids = set(int(item) for item in frame.cell_column("ID"))
        if previous and ids - previous and first_new_time is None:
            first_new_time = float(frame.simulation_time)
        assert previous <= ids or not previous
        previous = ids
    assert first_new_time == pytest.approx(2.75)
    assert by_time[2.25].cell_count == by_time[2.5].cell_count == 5
    assert by_time[2.75].cell_count > 5
    no_gate = frames["no_gate"]
    assert float(next(f for f in no_gate if float(f.simulation_time) == 1.0).cell_count) > 5
    assert by_time[2.0].cell_count < float(
        next(f for f in no_gate if float(f.simulation_time) == 2.0).cell_count)

    # Direct independent growth-response calculation from observed biomass rate
    # (fmol biomass/cell/min) and the unchanged gate parameters. The snapshot
    # biomass is the transport-step rate ending at that snapshot; divisions in
    # that snapshot's phenotype phase use it; new daughters reset to zero.
    from examples.metabolism.biomass_growth import biomass_cycle_entry_rate
    for biomass in by_time[2.0].cell_column("biomass_produced"):
        result = biomass_cycle_entry_rate(
            hybrid.FEEDBACK_CYCLE_RATE_PER_MIN, float(biomass), hybrid.FEEDBACK_BIOMASS_HALF)
        assert result.biomass_activation == 0 and result.cycle_entry_rate == 0
    positive_rates = []
    for biomass in by_time[2.25].cell_column("biomass_produced"):
        result = biomass_cycle_entry_rate(
            hybrid.FEEDBACK_CYCLE_RATE_PER_MIN, float(biomass), hybrid.FEEDBACK_BIOMASS_HALF)
        expected = float(biomass) / (hybrid.FEEDBACK_BIOMASS_HALF + float(biomass))
        assert result.biomass_activation == pytest.approx(expected)
        assert result.cycle_entry_rate == pytest.approx(
            hybrid.FEEDBACK_CYCLE_RATE_PER_MIN * expected)
        positive_rates.append(result.cycle_entry_rate)
    assert min(positive_rates) > 0.5 and max(positive_rates) < hybrid.FEEDBACK_CYCLE_RATE_PER_MIN

    # Oxygen switch and memory recovery remain coupled in the same scenario.
    assert float(by_time[1.0].substrate("oxygen").max()) <= 0.0201
    assert float(by_time[1.25].substrate("oxygen").max()) >= 0.199
    assert float(np.mean(by_time[1.25].cell_column("hypoxia_memory"))) < \
        float(np.mean(by_time[1.0].cell_column("hypoxia_memory")))
    assert all(float(frame.cell_column("extracellular_ph").min()) > 0 for frame in shared)

    # Restoration reverses suppression; lineages and later uptake respond.
    assert shared[-1].cell_count > by_time[2.0].cell_count
    assert int(np.max(shared[-1].lineage["generation"])) >= 1
    assert int(np.max(shared[-1].lineage["generation"])) < int(np.max(no_gate[-1].lineage["generation"]))
    assert shared[-1].cell_count < no_gate[-1].cell_count
    assert float(np.sum(by_time[2.25].cell_column("metabolic_consumption_glucose"))) > \
        float(np.sum(by_time[2.0].cell_column("metabolic_consumption_glucose"))) + 1.0
    assert _glucose_amount(shared[-1]) > _glucose_amount(no_gate[-1])

    # Gate effect is independent of volume feedback; volume feedback still changes
    # later uptake without changing the gate/no-gate division counts.
    gate_constant = frames["gate_constant_volume"]
    no_gate_constant = frames["no_gate_constant_volume"]
    assert [f.cell_count for f in shared] == [f.cell_count for f in gate_constant]
    assert [f.cell_count for f in no_gate] == [f.cell_count for f in no_gate_constant]
    assert _glucose_amount(shared[-1]) < _glucose_amount(gate_constant[-1]) - 0.1
    assert _glucose_amount(no_gate[-1]) < _glucose_amount(no_gate_constant[-1]) - 1.0
    assert gate_constant[-1].cell_count < no_gate_constant[-1].cell_count

    for name in ("gate", "no_gate", "gate_constant_volume", "no_gate_constant_volume"):
        _budget(frames[name], restored=True)
    _budget(scarce, restored=False)
    for name, series in frames.items():
        transitions = hybrid.mesh_transition_events(series)
        assert transitions["exits_by_id"] == [] and transitions["reentries_by_id"] == []

    # Summary readout consistency: founders are not counted as divisions, gate
    # rates are computed only over eligible pre-existing IDs and separately from
    # realized divisions; no-gate reports only the configured base rate.
    initial_ids = {int(item) for item in next(
        Snapshot(path) for path in sorted((tmp_path / "gate/run").glob("initial.json"))
    ).cell_column("ID")}
    gate_summary = hybrid.feedback_summary(shared, initial_ids, biomass_gate=True)
    no_gate_summary = hybrid.feedback_summary(no_gate, initial_ids, biomass_gate=False)
    assert sum(row["realized_divisions"] for row in gate_summary["time_series"]) == \
        shared[-1].cell_count - len(initial_ids)
    assert sum(row["realized_divisions"] for row in no_gate_summary["time_series"]) == \
        no_gate[-1].cell_count - len(initial_ids)
    gate_rows = {row["time_min"]: row for row in gate_summary["time_series"]}
    no_gate_rows = {row["time_min"]: row for row in no_gate_summary["time_series"]}
    assert gate_rows[0.25]["realized_divisions"] == 0
    assert gate_rows[2.0]["realized_divisions"] == 0
    assert gate_rows[2.0]["independent_gate_cycle_entry_rate_mean_per_min"] == 0
    assert gate_rows[2.25]["realized_divisions"] == 0
    assert gate_rows[2.25]["independent_gate_cycle_entry_rate_mean_per_min"] > 0.5
    assert gate_rows[2.75]["realized_divisions"] > 0
    assert no_gate_rows[0.25]["realized_divisions"] == 0
    assert no_gate_rows[0.25]["biomass_gate_enabled"] is False
    assert no_gate_rows[0.25]["independent_gate_cycle_entry_rate_mean_per_min"] is None
    assert no_gate_rows[0.25]["configured_cycle_entry_rate_per_min"] == \
        hybrid.FEEDBACK_CYCLE_RATE_PER_MIN
    assert no_gate_rows[0.75]["realized_divisions"] > 0


@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for feedback checks")
def test_native_hybrid_3d_feedback_restart_precision_and_gpu_modes(tmp_path):
    cells_folder = tmp_path / "cells"
    cells_folder.mkdir()
    (cells_folder / "cells.csv").write_text(hybrid.FEEDBACK_CELLS_TEXT)
    base = tmp_path / "gate-fp32"
    first = hybrid.run_native(base, scenario="feedback", cells_folder=cells_folder,
                              capacity=hybrid.FEEDBACK_CAPACITY, shared=True, biomass_gate=True)
    assert first.returncode == 0, first.stderr[-1200:] + first.stdout[-1200:]
    reference = _gate_frames(base)

    # Restart before restoration and continue through it.
    state = tmp_path / "feedback.pc"
    original_dir = tmp_path / "restart-original"
    resumed_dir = tmp_path / "restart-resumed"
    original_process = hybrid.run_native(
        original_dir, scenario="feedback", cells_folder=cells_folder,
        capacity=hybrid.FEEDBACK_CAPACITY, shared=True, biomass_gate=True,
        checkpoint=state, checkpoint_interval=1.5)
    assert original_process.returncode == 0, original_process.stderr[-1200:]
    assert state.stat().st_size > 0
    resumed_process = hybrid.run_native(
        resumed_dir, scenario="feedback", cells_folder=cells_folder,
        capacity=hybrid.FEEDBACK_CAPACITY, shared=True, biomass_gate=True,
        resume=state)
    assert resumed_process.returncode == 0, resumed_process.stderr[-1200:]
    original = {p.name: Snapshot(p) for p in hybrid.snapshot_paths(original_dir)}
    resumed = {p.name: Snapshot(p) for p in hybrid.snapshot_paths(resumed_dir)}
    assert resumed and max(float(f.simulation_time) for f in resumed.values()) == pytest.approx(3.75)
    assert any(float(f.simulation_time) > 2.0 for f in resumed.values())
    assert any(f.cell_count > 5 for f in resumed.values())
    for name, frame in resumed.items():
        assert name in original
        np.testing.assert_array_equal(frame.cells(), original[name].cells())
        np.testing.assert_array_equal(frame.fields(), original[name].fields())

    # FP32/FP64 agreement for both gate and no-gate feedback arms.
    fp64 = hybrid.ROOT / "build/fp64/project_gpu"
    if fp64.is_file():
        for label, gate in (("gate", True), ("no_gate", False)):
            fp32_dir = tmp_path / f"precision-{label}-fp32"
            fp64_dir = tmp_path / f"precision-{label}-fp64"
            p32 = hybrid.run_native(fp32_dir, scenario="feedback", cells_folder=cells_folder,
                                    capacity=hybrid.FEEDBACK_CAPACITY, shared=True,
                                    biomass_gate=gate)
            p64 = hybrid.run_native(fp64_dir, scenario="feedback", cells_folder=cells_folder,
                                    capacity=hybrid.FEEDBACK_CAPACITY, shared=True,
                                    biomass_gate=gate, executable=fp64)
            assert p32.returncode == 0 and p64.returncode == 0
            f32, f64 = _gate_frames(fp32_dir), _gate_frames(fp64_dir)
            assert [f.cell_count for f in f32] == [f.cell_count for f in f64]
            for a, b in zip(f32, f64):
                np.testing.assert_allclose(a.fields(), b.fields(), rtol=0, atol=2e-5)
                assert float(np.sum(a.cell_column("biomass_produced"))) == pytest.approx(
                    float(np.sum(b.cell_column("biomass_produced"))), abs=2e-5)

    # Two-GPU behavior when at least two devices are actually visible to CUDA.
    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_env is not None:
        visible = len([item for item in visible_env.split(",") if item.strip()])
    else:
        try:
            visible = len(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines())
        except Exception:
            visible = 0
    if visible >= 2:
        two_dir = tmp_path / "gate-2gpu"
        two = hybrid.run_native(two_dir, scenario="feedback", cells_folder=cells_folder,
                                capacity=hybrid.FEEDBACK_CAPACITY, shared=True,
                                biomass_gate=True, gpus=2)
        assert two.returncode == 0, two.stderr[-1200:]
        two_frames = _gate_frames(two_dir)
        assert len(two_frames) == len(reference)
        for a, b in zip(reference, two_frames):
            np.testing.assert_array_equal(a.cell_column("ID"), b.cell_column("ID"))
            np.testing.assert_array_equal(a.cells(), b.cells())
            np.testing.assert_array_equal(a.fields(), b.fields())


def test_mesh_transition_readout_distinguishes_crossings_exits_reentries():
    from types import SimpleNamespace

    class FakeFrame:
        def __init__(self, time, positions):
            self.simulation_time = time
            self._positions = np.asarray(positions, dtype=float)
            self._ids = np.arange(len(positions), dtype=np.uint64)
            self.mesh = SimpleNamespace(
                bounding_box=[-10.0, -10.0, -10.0, 10.0, 10.0, 10.0],
                coordinates=([-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]),
                voxel_volume=1000.0)

        def cell_column(self, name):
            if name == "ID":
                return self._ids
            if name == "position":
                return self._positions
            raise KeyError(name)

    frames = [
        FakeFrame(0.0, [[0.0, 0.0, 0.0]]),
        FakeFrame(1.0, [[20.0, 0.0, 0.0]]),  # exit
        FakeFrame(2.0, [[0.0, 0.0, 0.0]]),   # reentry
        FakeFrame(3.0, [[-8.0, 0.0, 0.0]]),  # genuine in-domain voxel crossing
    ]
    events = hybrid.mesh_transition_events(frames)
    assert len(events["exits_by_id"]) == 1 and events["exits_by_id"][0]["time_before_min"] == 0.0
    assert len(events["reentries_by_id"]) == 1 and events["reentries_by_id"][0]["time_before_min"] == 1.0
    assert len(events["crossings_by_id"]) == 1
    assert events["crossings_by_id"][0]["from_voxel"] == [1, 1, 1]
    assert events["crossings_by_id"][0]["to_voxel"] == [0, 1, 1]


def _tissue_summary(directory: Path) -> dict:
    initial = Snapshot(directory / "run/initial.json")
    frames_list = _gate_frames(directory)
    initial_ids = {int(item) for item in initial.cell_column("ID")}
    initial_pool = float(np.sum(
        np.asarray(initial.cell_column("intracellular_glucose"), dtype=float) *
        np.asarray(initial.cell_column("total_volume"), dtype=float) * 1e-3))
    return hybrid.tissue_summary(frames_list, initial_ids, initial_pool_fmol=initial_pool)


@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for tissue run")
def test_native_hybrid_3d_combined_moving_mechanical_gated_tissue(tmp_path):
    cells_folder = tmp_path / "cells"
    cells_folder.mkdir()
    (cells_folder / "cells.csv").write_text(hybrid.TISSUE_CELLS_TEXT)
    env = dict(os.environ, PHYSICELL_REPORT_PHASE_TIMES="1", PHYSICELL_REPORT_STATE="1")
    arms = {
        "combined": dict(shared=True, biomass_gate=True, pressure_gate=True,
                         volume_feedback=True, motility=True, mechanics=True),
        "static_gate": dict(shared=True, biomass_gate=True, pressure_gate=False,
                            volume_feedback=True, motility=False, mechanics=False),
        "moving_no_gate": dict(shared=True, biomass_gate=False, pressure_gate=False,
                               volume_feedback=True, motility=True, mechanics=True),
        "no_pressure_gate": dict(shared=True, biomass_gate=True, pressure_gate=False,
                                 volume_feedback=True, motility=True, mechanics=True),
        "no_volume_feedback": dict(shared=True, biomass_gate=True, pressure_gate=True,
                                   volume_feedback=False, motility=True, mechanics=True),
        "combined_shared_off": dict(shared=False, biomass_gate=True, pressure_gate=True,
                                    volume_feedback=True, motility=True, mechanics=True),
    }
    summaries = {}
    processes = {}
    series = {}
    for name, options in arms.items():
        directory = tmp_path / name
        process = hybrid.run_native(
            directory, scenario="tissue", cells_folder=cells_folder,
            capacity=hybrid.TISSUE_CAPACITY,
            env=env if name == "combined" else None, **options)
        assert process.returncode == 0, process.stderr[-1500:] + process.stdout[-1500:]
        processes[name] = process
        summaries[name] = _tissue_summary(directory)
        series[name] = _gate_frames(directory)
    assert all(summary["frames"] == 15 for summary in summaries.values())
    assert all(float(summary["final_time_min"]) == pytest.approx(3.75)
               for summary in summaries.values())

    combined = summaries["combined"]
    static = summaries["static_gate"]
    moving = summaries["moving_no_gate"]
    no_pressure = summaries["no_pressure_gate"]
    no_volume = summaries["no_volume_feedback"]

    # Sharing on/off is exact; actual GPU reuse and pH sharing engaged.
    for on, off in zip(series["combined"], series["combined_shared_off"]):
        np.testing.assert_array_equal(on.cell_column("ID"), off.cell_column("ID"))
        np.testing.assert_array_equal(on.cells(), off.cells())
        np.testing.assert_array_equal(on.fields(), off.fields())
    text = processes["combined"].stderr + processes["combined"].stdout
    hybrid_stats = re.search(r"CUDA hybrid eligible (\d+) leaders (\d+) comparisons (\d+) "
                             r"voxel_solves (\d+) shared_saved (\d+)", text)
    buffer_stats = re.search(r"CUDA buffer_shared voxel_solves (\d+) cells (\d+) cleared (\d+)", text)
    assert hybrid_stats and buffer_stats, text[-2000:]
    eligible, leaders, comparisons, solves, saved = map(int, hybrid_stats.groups())
    buf_solves, buf_cells, cleared = map(int, buffer_stats.groups())
    assert eligible > 0 and leaders < eligible and saved > 0 and comparisons > 0 and solves > 0
    assert buf_solves > 0 and buf_cells > buf_solves

    # Stable identities, actual spatial gradients, exposure history and pressure.
    initial_ids = {int(item) for item in Snapshot(
        tmp_path / "combined/run/initial.json").cell_column("ID")}
    final_ids = {int(item) for item in series["combined"][-1].cell_column("ID")}
    assert initial_ids <= final_ids
    assert sum(row["realized_divisions"] for row in combined["time_series"]) == len(final_ids) - len(initial_ids)
    for name, summary in summaries.items():
        assert summary["in_domain_cells"] + summary["outside_cells"] == summary["cells"]
        assert summary["reentries_by_id"] == []
    assert len(combined["exits_by_id"]) > 0
    assert combined["outside_cells"] >= len(combined["exits_by_id"])
    assert combined["exits_by_id"] and all(
        event["from_voxel"] is not None for event in combined["exits_by_id"])
    assert static["exits_by_id"] == [] and static["outside_cells"] == 0
    assert len(moving["exits_by_id"]) > len(combined["exits_by_id"])
    final_combined = series["combined"][-1]
    positions = final_combined.cell_column("position")
    inside_mask = np.asarray([hybrid.in_mesh(final_combined, pos) for pos in positions], dtype=bool)
    ph = np.asarray(final_combined.cell_column("extracellular_ph"), dtype=float)
    assert np.all(ph[inside_mask] > 0)
    assert np.all(ph[~inside_mask] == 0)
    restored = next(row for row in combined["time_series"] if row["time_min"] == 2.25)
    assert restored["glucose_field_range_mM"][1] - restored["glucose_field_range_mM"][0] > 0.2
    assert restored["oxygen_field_range_mM"][1] - restored["oxygen_field_range_mM"][0] > 0.1
    assert restored["in_domain_local_glucose_range_mM"][1] - \
        restored["in_domain_local_glucose_range_mM"][0] > 0.05
    assert restored["in_domain_hypoxia_memory_range"][1] - \
        restored["in_domain_hypoxia_memory_range"][0] > 0.05
    assert combined["final_in_domain_max_pressure"] > 0
    assert combined["lineage_max_generation"] >= 1
    assert np.any(final_combined.lineage["parent"] != np.uint64(2**64 - 1))

    # Combined tissue is not the isolated stress or static gate outcome:
    # mechanical/moving spatial exposure increases total later demand even with
    # fewer cells than static gate, pressure gate suppresses divisions, and
    # volume feedback increases demand without changing division count.
    assert combined["cells"] < static["cells"]
    assert combined["in_domain_cells"] < static["in_domain_cells"]
    assert combined["final_glucose_field_fmol"] < static["final_glucose_field_fmol"] - 2.0
    assert combined["cumulative_consumption_fmol"] > static["cumulative_consumption_fmol"] + 2.0
    assert moving["cells"] > combined["cells"]
    first_new_moving = next(row["time_min"] for row in moving["time_series"]
                            if row["realized_divisions"] > 0)
    first_new_combined = next(row["time_min"] for row in combined["time_series"]
                              if row["realized_divisions"] > 0)
    assert first_new_moving < 2.0 and first_new_combined >= hybrid.FEEDBACK_RESTORATION_TIME_MIN
    assert no_pressure["cells"] > combined["cells"]
    assert no_pressure["cumulative_consumption_fmol"] > combined["cumulative_consumption_fmol"]
    assert combined["final_in_domain_max_pressure"] > 0
    assert no_volume["cells"] == combined["cells"]
    assert no_volume["in_domain_cells"] == combined["in_domain_cells"]
    assert no_volume["final_glucose_field_fmol"] > combined["final_glucose_field_fmol"] + 1.0
    assert no_volume["cumulative_consumption_fmol"] < combined["cumulative_consumption_fmol"] - 1.0
    assert combined["lineage_max_generation"] < moving["lineage_max_generation"]

    # Conservation across medium event, intracellular pools, divisions, exits
    # and cell-surface exchange; acid release also closes.
    for name, summary in summaries.items():
        budget = summary["glucose_budget"]
        assert budget["max_residual_fmol"] < 1e-4, (name, budget)
        assert budget["max_acid_residual_fmol"] < 1e-4, (name, budget)
        assert budget["max_surface_exchange_residual_fmol"] < 1e-4, (name, budget)
        assert summary["cumulative_net_membrane_uptake_fmol"] > 0

@pytest.mark.gpu
@pytest.mark.skipif(not (hybrid.ROOT / "project_gpu").is_file(), reason="build project_gpu for stability run")
def test_native_hybrid_3d_stability_geometry_guard_and_refined_timestep_budget(tmp_path):
    default = hybrid.build_tissue_settings(cells_folder=".", dx=20)
    assert hybrid.voxel_occupancy(default, hybrid.TISSUE_CELLS_TEXT) < 1.0
    with pytest.raises(ValueError, match="occupancy"):
        hybrid.run_native(tmp_path / "invalid-space", scenario="tissue",
                          cells_folder=tmp_path / "invalid-space", dx=10, capacity=512)
    crowded = "x,y,z,type,volume\n0,0,0,HCT116,3000\n0.1,0,0,HCT116,6000\n"
    with pytest.raises(ValueError, match="occupancy"):
        hybrid.run_native(tmp_path / "invalid-cells", scenario="tissue",
                          cells_folder=tmp_path / "invalid-cells",
                          cells_text=crowded, capacity=512)
    directory = tmp_path / "refined-dt"
    process = hybrid.run_native(directory, scenario="tissue", cells_folder=directory,
                                capacity=512, diffusion_dt=0.125, snapshot_interval=0.125)
    assert process.returncode == 0, process.stderr[-1200:] + process.stdout[-1200:]
    series = frames(directory)
    assert len(series) == 30
    assert float(series[-1].simulation_time) == pytest.approx(hybrid.FEEDBACK_FINAL_TIME_MIN)
    initial = Snapshot(directory / "run/initial.json")
    initial_ids = set(int(item) for item in initial.cell_column("ID"))
    initial_pool = float(np.sum(
        np.asarray(initial.cell_column("intracellular_glucose"), dtype=float) *
        np.asarray(initial.cell_column("total_volume"), dtype=float) * 1e-3))
    summary = hybrid.tissue_summary(series, initial_ids, initial_pool_fmol=initial_pool)
    assert summary["cells"] > 0
    assert summary["glucose_budget"]["max_residual_fmol"] < 1e-4
    assert summary["glucose_budget"]["max_surface_exchange_residual_fmol"] < 1e-4
    assert summary["glucose_budget"]["max_acid_residual_fmol"] < 1e-4
    dt = 0.125
    integrated = sum(float(np.sum(frame.cell_column("metabolic_consumption_glucose"))) * dt
                     for frame in series)
    assert integrated == pytest.approx(summary["cumulative_consumption_fmol"], abs=1e-12)
