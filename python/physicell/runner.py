"""Launch simulations and read their artifacts."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from operator import index
from os import PathLike, fsencode
from pathlib import Path
from typing import Literal

from .snapshot import Snapshot


class SimulationError(RuntimeError):
    """The simulator exited unsuccessfully. Its output is in log_path."""

    def __init__(self, returncode: int, log_path: Path):
        self.returncode = returncode
        self.log_path = log_path
        super().__init__(f"PhysiCell exited with status {returncode}. See {log_path}")


@dataclass(frozen=True)
class RunResult:
    """Summary and artifact paths for one completed run."""

    directory: Path
    log_path: Path | None
    simulation_time: float
    time_units: str
    cell_count: int
    simulation_wall_seconds: float
    snapshots: tuple[Path, ...]

    @property
    def checkpoint_path(self) -> Path | None:
        """Return the latest complete restart file in this run, if written."""
        target = self.directory / "latest.pc"
        return target if target.is_file() else None

    @property
    def final_snapshot(self) -> Snapshot | None:
        """Open the final manifest if the run wrote snapshots."""
        return Snapshot(self.snapshots[-1]) if self.snapshots else None


@dataclass(frozen=True)
class _ModelInput:
    yaml: str


def run(
    model: str | PathLike[str] | _ModelInput,
    *,
    output_dir: str | PathLike[str],
    executable: str | PathLike[str] | None = None,
    cwd: str | PathLike[str] | None = None,
    snapshots: bool | None = None,
    snapshot_format: Literal["legacy", "compact"] | None = None,
    cell_capacity: int | None = None,
    gpus: int | None = None,
    host_volume_slots: int = 0,
    host_columns: bool = False,
    checkpoint_interval: float | None = None,
    resume_from: str | PathLike[str] | None = None,
    timeout: float | None = None,
) -> RunResult:
    """Run a YAML model in a fresh process and write artifacts to a new directory.

    Relative paths passed to this function resolve from the Python working
    directory. The simulator resolves paths inside the YAML relative to cwd.
    cell_capacity overrides the total CUDA slot count across all devices.
    gpus selects how many visible, peer-connected GPUs share this simulation.
    host_volume_slots puts four volume components in pinned host memory
    for the last N reserved slots. host_columns maps eligible observation
    and death-rate columns into pinned RAM. Both options default to device storage.
    snapshot_format selects the on-disk layout for saved snapshots.
    checkpoint_interval writes latest.pc in output_dir at the specified
    interval in simulation time units. resume_from loads a previous restart
    file. Only the frames written by this process appear in the result.
    """
    if snapshot_format is not None and snapshot_format not in ("legacy", "compact"):
        raise ValueError("snapshot_format must be 'legacy' or 'compact'")
    if checkpoint_interval is not None:
        if isinstance(checkpoint_interval, bool) or not isinstance(checkpoint_interval, Real):
            raise TypeError("checkpoint_interval must be a number")
        checkpoint_interval = float(checkpoint_interval)
        if not math.isfinite(checkpoint_interval) or checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be finite and positive")
    source = Path(resume_from).resolve(strict=True) if resume_from is not None else None
    if source is not None and not source.is_file():
        raise ValueError("resume_from must refer to a checkpoint file")
    native_size_max = (1 << (8 * struct.calcsize("P"))) - 1
    if gpus is not None:
        if isinstance(gpus, bool):
            raise TypeError("gpus must be an integer")
        gpus = index(gpus)
        if not 1 <= gpus <= 2**31 - 1:
            raise ValueError("gpus must be a positive device count")
    if cell_capacity is not None:
        if isinstance(cell_capacity, bool):
            raise TypeError("cell_capacity must be an integer")
        capacity = index(cell_capacity)
        if not 1 <= capacity <= native_size_max:
            raise ValueError(f"cell_capacity must be between 1 and {native_size_max}")

    if not isinstance(host_columns, bool):
        raise TypeError("host_columns must be a bool")
    if isinstance(host_volume_slots, bool):
        raise TypeError("host_volume_slots must be an integer")
    host_volume_slots = index(host_volume_slots)
    if not 0 <= host_volume_slots <= native_size_max:
        raise ValueError(f"host_volume_slots must be between 0 and {native_size_max}")
    if cell_capacity is not None and host_volume_slots > capacity:
        raise ValueError("host_volume_slots cannot exceed cell_capacity")

    directory = Path(output_dir).resolve()
    if isinstance(model, _ModelInput):
        try:
            native = import_module("._native", __package__)
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}._native":
                raise
            raise RuntimeError("Install a PhysiCell CUDA wheel to simulate models.") from error
        except ImportError as error:
            raise RuntimeError(f"Could not load the PhysiCell CUDA engine: {error}") from error

        directory.mkdir(parents=True)
        model_path = directory / "model.yaml"
        model_path.write_text(model.yaml, encoding="utf-8")
        native.simulate(
            fsencode(model_path),
            fsencode(directory),
            fsencode(source) if source is not None else None,
            checkpoint_interval or 0.0,
            -1 if snapshots is None else int(bool(snapshots)),
            snapshot_format == "legacy",
            gpus or 0,
            host_volume_slots,
            capacity if cell_capacity is not None else 0,
            host_columns,
        )
        return _read_result(directory, None, source)

    work_dir = Path(cwd).resolve(strict=True) if cwd is not None else Path.cwd()
    if not work_dir.is_dir():
        raise NotADirectoryError(work_dir)
    model_path = Path(model).resolve(strict=True)
    if executable is None:
        local = work_dir / "project_gpu"
        binary = local if local.is_file() else shutil.which("project_gpu")
        if binary is None:
            raise FileNotFoundError("Build project_gpu or pass its path as executable")
    else:
        binary = Path(executable).resolve(strict=True)

    directory.mkdir(parents=True)
    log_path = directory / "run.log"
    command = [str(binary), str(model_path), "--run-dir", str(directory)]
    if cell_capacity is not None:
        command.extend(("--capacity", str(capacity)))
    if gpus is not None:
        command.extend(("--gpus", str(gpus)))
    if host_columns:
        command.extend(("--host-columns", "on"))
    if host_volume_slots:
        command.extend(("--host-volume-slots", str(host_volume_slots)))
    if snapshots is not None:
        command.extend(("--snapshots", "on" if snapshots else "off"))
    if snapshot_format is not None:
        command.extend(("--snapshot-format", snapshot_format))
    if checkpoint_interval is not None:
        command.extend(
            ("--checkpoint", str(directory / "latest.pc"), "--checkpoint-interval", str(checkpoint_interval))
        )
    if source is not None:
        command.extend(("--resume", str(source)))
    with log_path.open("xb") as log:
        completed = subprocess.run(
            command, cwd=work_dir, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
        )
    if completed.returncode:
        raise SimulationError(completed.returncode, log_path)

    return _read_result(directory, log_path, source)


def _read_result(directory: Path, log_path: Path | None, source: Path | None) -> RunResult:
    summary = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if summary.get("schema_version") != 1:
        raise ValueError("Unsupported PhysiCell run summary schema version")
    manifests = ()
    if summary["snapshots"]:
        numbered = [path for path in directory.glob("output*.json")
                    if re.fullmatch(r"output[0-9]+", path.stem)]
        numbered.sort(key=lambda path: int(path.stem.removeprefix("output")))
        initial = ((directory / "initial.json").resolve(strict=True),) if source is None else ()
        manifests = (*initial, *numbered, (directory / "final.json").resolve(strict=True))
    return RunResult(
        directory=directory,
        log_path=log_path,
        simulation_time=summary["simulation_time"],
        time_units=summary["time_units"],
        cell_count=summary["cell_count"],
        simulation_wall_seconds=summary["simulation_wall_seconds"],
        snapshots=manifests,
    )
