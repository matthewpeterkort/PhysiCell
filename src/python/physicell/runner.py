"""Launch simulations and read their artifacts."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from operator import index
from os import PathLike, environ, fsencode
from pathlib import Path
from typing import Literal

from .snapshot import Snapshot


@dataclass(frozen=True)
class RunResult:
    """Summary and artifact paths for one completed run."""

    directory: Path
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


def _select_backend(*, require_device=True):
    requested = environ.get("PHYSICELL_BACKEND")
    backends = ("cuda", "xpu")
    if requested is not None:
        if requested not in backends:
            raise ValueError("PHYSICELL_BACKEND must be cuda or xpu")
        backends = (requested,)

    errors = []
    for backend in backends:
        package = f"physicell_{backend}"
        try:
            native = import_module(f"{package}._native")
            if require_device:
                native.check_device()
        except ModuleNotFoundError as error:
            if error.name not in {package, f"{package}._native"}:
                raise
            errors.append(f"Install 'physicell[{backend}]' for {backend.upper()} support.")
        except (ImportError, RuntimeError) as error:
            errors.append(f"{backend.upper()} unavailable: {error}")
        else:
            return native
    raise RuntimeError("No usable PhysiCell GPU backend. " + " ".join(errors))


def _simulate(
    model_buffer: bytes,
    *,
    output_dir: str | PathLike[str],
    snapshots: bool | None = None,
    snapshot_format: Literal["legacy", "compact"] | None = None,
    cell_capacity: int | None = None,
    gpus: int | None = None,
    host_volume_slots: int = 0,
    host_columns: bool = False,
    checkpoint_interval: float | None = None,
    resume_from: str | PathLike[str] | None = None,
) -> RunResult:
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
    native = _select_backend()

    directory.mkdir(parents=True)
    # Keep the exact input as a run artifact, even if the engine fails.
    (directory / "model.bin").write_bytes(model_buffer)
    native.simulate_flatbuffer(
        model_buffer,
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
    return _read_result(directory, source)


def _read_result(directory: Path, source: Path | None) -> RunResult:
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
        simulation_time=summary["simulation_time"],
        time_units=summary["time_units"],
        cell_count=summary["cell_count"],
        simulation_wall_seconds=summary["simulation_wall_seconds"],
        snapshots=manifests,
    )
