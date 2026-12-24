"""Run matched flat-well drug-response simulations and report live cell counts."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index
from os import PathLike
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .microscopy import NuclearProjection
from .model import Model, _valid_seed
from .runner import _read_result
from .snapshot import Snapshot


def _validate_seeds(seeds: Sequence[int]) -> None:
    if (not seeds or any(not _valid_seed(seed) for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected unique unsigned 32-bit seeds")


def _enabled(value) -> bool:
    return str(value).lower() == "true"


def _steps(time: float, step: float, label: str) -> int:
    if not math.isfinite(time) or time < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    count = round(time / step)
    if not math.isclose(time, count * step, rel_tol=0, abs_tol=step * 1e-7):
        raise ValueError(f"{label} must be a multiple of {step:g}")
    return count


@dataclass(frozen=True, kw_only=True)
class FieldOfView:
    """A half-open microscope window in model coordinates."""

    name: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float] | None = None
    projection: NuclearProjection | None = None

    def __post_init__(self):
        axes = (self.x, self.y) if self.z is None else (self.x, self.y, self.z)
        if not self.name or any(len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] >= bounds[1]
                                for bounds in axes):
            raise ValueError("A field of view requires a name and increasing finite bounds")
        if self.projection is not None and not isinstance(self.projection, NuclearProjection):
            raise ValueError("Expected NuclearProjection")

    @classmethod
    def read(cls, data):
        if data.get("projection") is not None:
            data = {**data, "projection": NuclearProjection(**data["projection"])}
        return cls(**data)

    def select(self, frame, positions, *, present=None):
        """Filter centroids by focus before projecting the remaining nuclei."""
        selected = ((self.x[0] <= positions[:, 0]) & (positions[:, 0] < self.x[1])
                    & (self.y[0] <= positions[:, 1]) & (positions[:, 1] < self.y[1]))
        if self.z is not None:
            selected &= (self.z[0] <= positions[:, 2]) & (positions[:, 2] < self.z[1])
        if present is not None:
            selected &= present
        if self.projection and selected.any():
            shape = tuple(math.ceil((b - a) / self.projection.pixel_um) for a, b in (self.y, self.x))
            xyz = positions[selected] - [self.x[0], self.y[0], 0]
            volume = frame.cell_column("nuclear_volume")[selected]
            fractions = self.projection.visible_fractions(shape, xyz, volume)
            selected[selected] = fractions >= self.projection.minimum_visible_fraction
        return selected


@dataclass(frozen=True, kw_only=True)
class FlatWellAssay:
    """Compare one model's response to bath concentrations against a zero-dose control.

    Supply a planar model with its initial cells, baseline behavior and drug rules.
    Times and concentrations use the model's declared units. Every dose condition
    uses the same seeds and bath schedule. A bath event replaces the named drug
    field uniformly. Other medium changes can be supplied in the base model.
    Select scalar snapshot columns in cell_readouts to save per-cell time
    courses in each well directory, including exact IDs and death flags.
    """

    model: Model
    drug: str
    concentrations: Sequence[float]
    dose_times: Sequence[float]
    seeds: Sequence[int]
    sample_interval: float
    washout_times: Sequence[float] = ()
    fields_of_view: Sequence[FieldOfView] = ()
    phase_bins: Mapping[str, Sequence[int]] | None = None
    record_lineage: bool = False
    record_material: bool = False
    cell_readouts: Sequence[str] = ()

    def run(
        self,
        output_dir: str | PathLike[str],
        *,
        executable: str | PathLike[str] | None = None,
        gpus: int | None = None,
        cell_capacity: int | None = None,
    ) -> Path:
        """Run each well and return the path to the replicate-level counts CSV."""
        if not _enabled(self.model.settings.get("domain", {}).get("use_2D", False)):
            raise ValueError("FlatWellAssay requires domain.use_2D")
        if any(isinstance(value, bool) for value in self.concentrations):
            raise ValueError("concentrations must be numbers")
        doses = tuple(sorted(float(value) for value in self.concentrations))
        if (len(doses) < 2 or doses[0] != 0 or len(set(doses)) != len(doses)
                or any(not math.isfinite(dose) or dose < 0 for dose in doses)):
            raise ValueError("Supply distinct finite nonnegative concentrations, including zero and a positive dose")
        if not self.seeds or any(isinstance(value, bool) for value in self.seeds):
            raise ValueError("Supply distinct unsigned integer seeds")
        seeds = tuple(index(value) for value in self.seeds)
        _validate_seeds(seeds)
        for name, value in (("gpus", gpus), ("cell_capacity", cell_capacity)):
            if value is not None and (isinstance(value, bool) or index(value) < 1):
                raise ValueError(f"{name} must be a positive integer")

        settings = self.model.settings
        field = next((item for item in settings.get("microenvironment_setup", {}).get("substrates", ())
                      if item["name"] == self.drug), None)
        if field is None or not field.get("units"):
            raise ValueError("Declare the drug as a model substrate with concentration units")
        boundaries = [field.get("Dirichlet_boundary_condition", {}), *field.get("Dirichlet_options", ())]
        if float(field.get("initial_condition", 0)) != 0 or any(
            _enabled(boundary.get("enabled", False)) for boundary in boundaries
        ):
            raise ValueError("The drug field must start at zero and have no fixed concentration faces")
        if any(event["substrate"] == self.drug
               for key in ("medium_schedule", "boundary_schedule") for event in settings.get(key, ())):
            raise ValueError("Declare the drug schedule in FlatWellAssay")

        dt = float(settings["overall"].get("dt_diffusion", 0.01))
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt_diffusion must be finite and positive")
        duration_steps = _steps(self.model.duration, dt, "Model duration")
        interval_steps = _steps(self.sample_interval, dt, "Sample interval")
        if not interval_steps or not duration_steps or duration_steps % interval_steps:
            raise ValueError("Sample interval must be positive and divide the model duration")
        dose_steps = tuple(_steps(time, dt, "Dose time") for time in self.dose_times)
        washout_steps = tuple(_steps(time, dt, "Washout time") for time in self.washout_times)
        all_steps = dose_steps + washout_steps
        if (not dose_steps or len(set(all_steps)) != len(all_steps)
                or max(all_steps) >= duration_steps
                or any(step <= min(dose_steps) for step in washout_steps)):
            raise ValueError("Use distinct events before the endpoint, with a dose before any washout")

        phase_bins = {name: tuple(index(code) for code in codes) for name, codes in (self.phase_bins or {}).items()}
        assigned_codes = [code for codes in phase_bins.values() for code in codes]
        if any(not name or name == "unmapped" or not codes for name, codes in phase_bins.items()) or (
            len(assigned_codes) != len(set(assigned_codes))
        ):
            raise ValueError("Phase bins need unique codes, nonempty names and a separate unmapped category")
        windows = tuple(self.fields_of_view)
        names = [window.name for window in windows]
        if "well" in names or len(set(names)) != len(names):
            raise ValueError("Fields of view need unique names other than well")
        readouts = tuple(self.cell_readouts)
        reserved = {"dose", "seed", "time", "ID", "cell_type", "dead"}
        if (isinstance(self.cell_readouts, str) or any(not isinstance(n, str) or not n for n in readouts)
                or reserved.intersection(readouts) or len(set(readouts)) != len(readouts)):
            raise ValueError("cell_readouts requires distinct scalar names beyond dose, seed, time, ID, cell_type and dead")

        binary = Path(executable).resolve(strict=True) if executable is not None else None
        root = Path(output_dir).resolve()
        root.mkdir(parents=True)
        time_units = settings["overall"].get("time_units", "min")
        (root / "assay.json").write_text(json.dumps({
            "schema_version": 1,
            "drug": self.drug,
            "concentration_units": field["units"],
            "time_units": time_units,
            "concentrations": doses,
            "dose_times": sorted(step * dt for step in dose_steps),
            "washout_times": sorted(step * dt for step in washout_steps),
            "sample_interval": interval_steps * dt,
            "duration": self.model.duration,
            "seeds": seeds,
            "phase_bins": phase_bins,
            "fields_of_view": [{"name": window.name, "x": window.x, "y": window.y} for window in windows],
            "record_lineage": self.record_lineage,
            "record_material": self.record_material,
            **({"cell_readouts": readouts} if readouts else {}),
        }, indent=2) + "\n", encoding="utf-8")

        controls = {}
        first_dose = min(dose_steps)
        replicates = []
        summaries = []
        observations = []
        material = []
        for dose_index, dose in enumerate(doses):
            dose_rows = {step: [] for step in range(0, duration_steps + 1, interval_steps)}
            for seed in seeds:
                case = root / f"dose-{dose_index:03d}" / f"seed-{seed}"
                model = Model(settings=settings, seed=seed, input_root=self.model.input_root)
                if self.record_lineage:
                    model.settings["track_lineage"] = True
                schedule = model.settings.setdefault("medium_schedule", [])
                for step in sorted(all_steps):
                    schedule.append({
                        "time": step * dt, "substrate": self.drug, "fraction": 1.0,
                        "concentration": dose if step in dose_steps else 0.0,
                    })
                # The native loop takes a step at the configured horizon.
                model.duration = (duration_steps - 0.5) * dt
                model.settings.setdefault("save", {}).setdefault("full_data", {}).update(
                    interval=interval_steps * dt, enable=True,
                )
                if binary is None:
                    result = model.simulate(output_dir=case, snapshots=True, gpus=gpus, cell_capacity=cell_capacity)
                else:
                    case.mkdir(parents=True)
                    model_path = case / "model.yaml"
                    model_path.write_text(model.to_yaml(), encoding="utf-8")
                    command = [str(binary), str(model_path), "--run-dir", str(case), "--snapshots", "on"]
                    for flag, value in (("--gpus", gpus), ("--capacity", cell_capacity)):
                        if value is not None:
                            command.extend((flag, str(value)))
                    with (case / "simulation.log").open("w", encoding="utf-8") as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                    result = _read_result(case, None)
                frames = _assay_frames(result.snapshots, dt, interval_steps, duration_steps)
                if readouts:
                    _save_cell_readouts(case / "cell_readouts.csv", frames, dose, seed, readouts)
                counts = _well_counts(frames)
                if windows or phase_bins:
                    observations.extend(_field_observations(frames, dose, seed, windows, phase_bins))
                if self.record_material:
                    for frame in frames.values():
                        for compartment, values in frame.well_material_fmol().items():
                            material.extend((dose, seed, frame.simulation_time, compartment, name, amount)
                                            for name, amount in values.items())
                live_by_step = {step: live for step, live, _ in counts}
                if dose == 0:
                    controls[seed] = live_by_step
                control_by_step = controls[seed]
                for step, live, dead in counts:
                    control = control_by_step[step]
                    relative = live / control if control else None
                    gr = None
                    if step > first_dose and first_dose in live_by_step:
                        gr = _growth_rate_inhibition(
                            live, live_by_step[first_dose], control, control_by_step[first_dose],
                        )
                    dose_rows[step].append((live, relative, gr))
                    baseline = live_by_step.get(first_dose, 0)
                    elapsed = (step - first_dose) * dt if step >= first_dose else None
                    since_dose = live / baseline if elapsed is not None and baseline else None
                    replicates.append((dose, seed, step * dt, live, dead, relative, gr, case.relative_to(root),
                                       elapsed, since_dose))
            for step, rows in dose_rows.items():
                live_values = [live for live, _, _ in rows]
                ratios = [ratio for _, ratio, _ in rows if ratio is not None]
                gr_values = [gr for _, _, gr in rows if gr is not None]
                summaries.append((dose, step * dt, len(rows), mean(live_values),
                                  stdev(live_values) if len(rows) > 1 else None, len(ratios),
                                  mean(ratios) if ratios else None, stdev(ratios) if len(ratios) > 1 else None,
                                  len(gr_values), mean(gr_values) if gr_values else None))

        with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dose", "time", "replicates", "mean_live_cells", "sd_live_cells",
                             "normalized_replicates", "mean_live_fraction_of_vehicle", "sd_live_fraction_of_vehicle",
                             "gr_replicates", "mean_gr"))
            writer.writerows(summaries)
        counts_path = root / "counts.csv"
        with counts_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dose", "seed", "time", "live_cells", "dead_cells_present",
                             "live_fraction_of_vehicle", "gr", "run_directory", "time_since_first_dose",
                             "live_population_since_dose"))
            writer.writerows(replicates)
        if windows or phase_bins:
            with (root / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("dose", "seed", "time", "field", "live_cells", "dead_cells_present",
                                 "newly_visible", "no_longer_visible", "phase_bin", "phase_live_cells",
                                 "phase_live_fraction"))
                writer.writerows(observations)
        if self.record_material:
            with (root / "material.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("dose", "seed", "time", "compartment", "quantity", "fmol"))
                writer.writerows(material)
        return counts_path


def _save_cell_readouts(path, frames, dose, seed, readouts):
    columns = ("ID", "cell_type", "dead", *readouts)
    first = next(iter(frames.values()))
    scalar = {c["name"] for c in first.metadata["cells"]["columns"] if c["size"] == 1}
    if missing := set(columns) - scalar:
        raise ValueError(f"Expected scalar cell readouts. Missing or vector columns {sorted(missing)}")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dose", "seed", "time", *columns))
        for frame in frames.values():
            if frame.cell_count:
                values = (frame.cell_column(column) for column in columns)
                writer.writerows((dose, seed, frame.simulation_time, *row) for row in zip(*values, strict=True))


def _growth_rate_inhibition(live: int, initial: int, control: int, initial_control: int) -> float | None:
    if initial == 0 or initial_control == 0 or control <= initial_control:
        return None
    if live == 0:
        return -1.0
    control_growth = math.log1p((control - initial_control) / initial_control)
    treated_growth = math.log(live / initial)
    try:
        return math.expm1(math.log(2) * treated_growth / control_growth)
    except OverflowError:
        return None


def _assay_frames(paths, dt, interval_steps, duration_steps):
    frames = {}
    for path in paths:
        frame = Snapshot(path)
        time = frame.simulation_time
        step = round(time / dt)
        if abs(time - step * dt) >= dt / 4 or step > duration_steps or step % interval_steps:
            raise RuntimeError(f"Unexpected assay snapshot time in {path}")
        frames[step] = frame

    for step in range(0, duration_steps + 1, interval_steps):
        if step not in frames:
            raise RuntimeError(f"Missing assay snapshot at {step * dt:g}")
    return dict(sorted(frames.items()))


def _well_counts(frames):
    counts = []
    for step, frame in frames.items():
        dead = int(np.count_nonzero(frame.cell_column("dead"))) if frame.cell_count else 0
        counts.append((step, frame.cell_count - dead, dead))
    return counts


def _field_observations(frames, dose, seed, windows, phase_bins):
    visible_before = {}
    for frame in frames.values():
        if frame.cell_count:
            ids = frame.cell_column("ID")
            dead = frame.cell_column("dead").astype(bool)
            positions = frame.cell_column("position") if windows else None
            phases = frame.cell_column("current_phase") if phase_bins else None
        else:
            ids = np.empty(0, dtype=np.uint64)
            dead = np.empty(0, dtype=bool)
            positions = np.empty((0, 3))
            phases = np.empty(0, dtype=int)
        views = {"well": np.ones(frame.cell_count, dtype=bool)}
        for window in windows:
            views[window.name] = window.select(frame, positions)
        for name, selected in views.items():
            visible = set(ids[selected])
            prior = visible_before.get(name)
            visible_before[name] = visible
            dead_count = int(np.count_nonzero(dead[selected]))
            live = len(visible) - dead_count
            prefix = (dose, seed, frame.simulation_time, name, live, dead_count,
                      len(visible - prior) if prior is not None else None,
                      len(prior - visible) if prior is not None else None)
            if not phase_bins:
                yield (*prefix, None, None, None)
                continue
            mapped = 0
            for label, codes in phase_bins.items():
                count = int(np.count_nonzero(np.isin(phases[selected & ~dead], codes)))
                yield (*prefix, label, count, count / live if live else None)
                mapped += count
            yield (*prefix, "unmapped", live - mapped, (live - mapped) / live if live else None)
