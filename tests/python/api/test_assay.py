import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from physicell import Model
from physicell.assay import FlatWellAssay

ROOT = Path(__file__).resolve().parents[3]


def test_flat_well_keeps_control_matched_and_counts_only_live_cells(tmp_path, monkeypatch):
    model = Model.from_yaml(ROOT / "tests/fixtures/wells/native/model.yaml", input_root=ROOT)
    frames = {}

    def simulate(case, *, output_dir, **options):
        assert options["snapshots"]
        assert case.input_root == ROOT
        assert case.duration == 119.875
        seed = case.settings["options"]["random_seed"]
        dose, washout = case.settings["medium_schedule"]
        assert (dose["time"], washout["time"]) == (30, 90)
        assert dose["fraction"] == washout["fraction"] == 1
        assert washout["concentration"] == 0
        paths = []
        for time in (0, 30, 60, 90, 120, 120):
            dead = int(time > 30 and dose["concentration"] > 0)
            flags = np.array([0] * (seed - dead) + [1] * dead)
            path = output_dir / str(len(paths))
            paths.append(path)
            frames[path] = SimpleNamespace(
                simulation_time=time, cell_count=len(flags), cell_column=lambda _, data=flags: data
            )
        return SimpleNamespace(snapshots=paths)

    monkeypatch.setattr(Model, "simulate", simulate)
    monkeypatch.setattr("physicell.assay.Snapshot", frames.__getitem__)

    assay = FlatWellAssay(
        model=model, drug="demo_compound", concentrations=(1, 0),
        dose_times=(30,), washout_times=(90,), seeds=(2, 4), sample_interval=30,
    )
    path = assay.run(tmp_path / "assay")

    assert model.duration == 120
    assert "medium_schedule" not in model.settings
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    endpoints = [row for row in rows if row["time"] == "120.0" and row["dose"] == "1.0"]
    assert [int(row["live_cells"]) for row in endpoints] == [1, 3]
    assert [int(row["dead_cells_present"]) for row in endpoints] == [1, 1]
    assert [float(row["live_fraction_of_vehicle"]) for row in endpoints] == [0.5, 0.75]
    with path.with_name("summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))[-1]
    assert float(summary["mean_live_fraction_of_vehicle"]) == 0.625
    assert float(summary["mean_live_cells"]) == 2
    assert summary["mean_gr"] == ""


def test_flat_well_requires_aligned_events_before_creating_output(tmp_path):
    assay = FlatWellAssay(
        model=Model.from_yaml(ROOT / "tests/fixtures/wells/native/model.yaml", input_root=ROOT), drug="demo_compound",
        concentrations=(0, 1), dose_times=(30.1,), seeds=(17,), sample_interval=30,
    )
    path = tmp_path / "assay"
    with pytest.raises(ValueError, match="Dose time must be a multiple"):
        assay.run(path)
    assert not path.exists()


def test_growth_rate_inhibition_accounts_for_vehicle_growth():
    from physicell.assay import _growth_rate_inhibition

    assert _growth_rate_inhibition(20, 10, 20, 10) == 1
    assert _growth_rate_inhibition(10, 10, 20, 10) == 0
    assert _growth_rate_inhibition(5, 10, 20, 10) == -0.5
    assert _growth_rate_inhibition(0, 10, 20, 10) == -1
    assert _growth_rate_inhibition(5, 10, 10, 10) is None


def test_field_observations_keep_phase_bins_and_visibility_distinct():
    from physicell.assay import FieldOfView, _field_observations

    def frame(time, x, dead):
        columns = {
            "ID": np.array([2**54, 2**54 + 1], dtype=np.uint64),
            "dead": np.array(dead),
            "position": np.column_stack((x, [0, 0], [0, 0])),
            "current_phase": np.array([4, 10]),
        }
        return SimpleNamespace(simulation_time=time, cell_count=2, cell_column=columns.__getitem__)

    first = frame(0, [-1, 1], [0, 0])
    second = frame(1, [1, 0], [0, 1])
    window = FieldOfView(name="center", x=(-1, 1), y=(-1, 1))
    rows = list(_field_observations({0: first, 1: second}, 1, 0, (window,), {"G1": (4,), "S/G2": (10, 12)}))
    before, after = (next(row for row in rows if row[2:4] == (time, "center") and row[8] == "G1")
                     for time in (0, 1))
    assert before[4:] == (1, 0, None, None, "G1", 1, 1)
    assert after[4:] == (0, 1, 1, 1, "G1", 0, None)


def test_well_readouts_stream_exact_ids_and_selected_scalar_values(tmp_path):
    from physicell.assay import _save_cell_readouts

    columns = dict(ID=np.array([2**54 + 1], dtype=np.uint64), cell_type=[7], dead=[0], quiescent=[1])
    frame = SimpleNamespace(
        metadata={"cells": {"columns": [{"name": key, "size": 1} for key in columns]}},
        simulation_time=0, cell_count=1, cell_column=columns.__getitem__,
    )
    path = tmp_path / "readouts.csv"
    _save_cell_readouts(path, {0: frame, 1: SimpleNamespace(cell_count=0)}, 0.25, 3, ("quiescent",))
    with path.open() as stream:
        assert list(csv.reader(stream)) == [
            ["dose", "seed", "time", "ID", "cell_type", "dead", "quiescent"],
            ["0.25", "3", "0", str(2**54 + 1), "7", "0", "1"],
        ]
    with pytest.raises(ValueError, match="missing_signal"):
        _save_cell_readouts(path, {0: frame}, 0.25, 3, ("missing_signal",))


def test_depth_window_and_camera_ranking_keep_equal_depths_unordered():
    from physicell.assay import FieldOfView
    from physicell.microscopy import NuclearProjection

    volume = np.array([1, 1, 8, 0]) * 4 * np.pi / 3
    frame = SimpleNamespace(cell_column=lambda name: volume)
    xyz = np.array([[8, 8, 2], [8, 8, 2], [8, 8, 12], [8, 8, 4]])
    # Two coincident disks have 5 pixels each. The deeper disk has 13.
    view = NuclearProjection(camera="below", pixel_um=1, minimum_visible_fraction=0.75)
    np.testing.assert_allclose(view.visible_fractions((20, 20), xyz, volume), [1, 1, 8 / 13, 0])
    field = dict(name="bottom", x=(0, 20), y=(0, 20))
    focused = FieldOfView(**field, z=(2, 12), projection=view)
    assert focused.select(frame, xyz).tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="bounds"):
        FieldOfView(**field, z=(3, 3))
    with pytest.raises(ValueError, match="pixel"):
        NuclearProjection(camera="above", pixel_um=0, minimum_visible_fraction=1)
