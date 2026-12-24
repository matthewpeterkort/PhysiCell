"""Freeze, validate and run independent cases from one well study."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from ..analysis.receipts import check_case
from ..assay import _assay_frames
from ..runner import _read_result
from ..study_profiles import canonical, digest, fingerprint

if TYPE_CHECKING:
    from ..study import WellStudy


def prepare_study(study, output, *, executable, backend, revision, capacity, diagnostic, checkpoint_interval,
                  temporary_snapshots) -> PreparedStudy:
    root = Path(output).resolve()
    binary = Path(executable).resolve(strict=True)
    if not backend or not revision or type(capacity) is not int or capacity < max(1, study.protocol.plated_cells):
        raise ValueError("Record backend, revision and sufficient native capacity")
    if checkpoint_interval is not None and (not math.isfinite(checkpoint_interval) or checkpoint_interval <= 0):
        raise ValueError("Invalid checkpoint clock")
    if temporary_snapshots is not None and not Path(temporary_snapshots).is_dir():
        raise ValueError("Temporary snapshot storage requires an existing scratch directory")
    cases = study.resolve()
    metadata = {"schema_version": 1, "case_receipts": True, "protocol": asdict(study.protocol), "observation": asdict(study.observation),
                "seeds": study.seeds, "inventories": study.inventories, "diagnostic": diagnostic,
                "binary_sha256": fingerprint(binary), "backend": backend, "revision": revision,
                "capacity": capacity, "checkpoint_interval": checkpoint_interval, "cases": [],
                "retain_snapshots": temporary_snapshots is None, "replicate_inputs": {}}
    replicate_seeds = {}
    for case in cases:
        if not metadata["cases"]:
            root.mkdir(parents=True)
        replicate = case.well.replicate
        metadata["replicate_inputs"].setdefault(replicate, {
            "positions": case.positions, "positions_sha256": case.plating_sha256,
            "resolved_count": case.plated_cells,
        })
        replicate_seeds.setdefault(replicate, set()).add(case.seed)
        directory = root / case.key
        directory.mkdir(parents=True)
        model = case.model.to_yaml()
        (directory / "model.yaml").write_text(model, encoding="utf-8")
        (directory / "coverage.json").write_text(canonical(case.coverage), encoding="utf-8")
        metadata["cases"].append({"path": case.key, "well": case.well.name, "replicate": case.well.replicate,
                                  "variant": case.variant, "volume_ml": case.volume_ml, "seed": case.seed,
                                  "plating_input": {"path": case.positions, "sha256": case.plating_sha256,
                                                    "resolved_count": case.plated_cells},
                                  "input_sha256": case.inputs,
                                  "founder_materialization": [asdict(row) for row in case.founders],
                                  "model_sha256": digest(model.encode()), "coverage_sha256":
                                  fingerprint(directory / "coverage.json"), "evidence": case.coverage["status"]})
    for replicate, seeds in replicate_seeds.items():
        metadata["replicate_inputs"][replicate]["seeds"] = sorted(seeds)
    reused = {}
    for identity in metadata["cases"]:
        source = identity["plating_input"]
        key = (source["sha256"], identity["seed"], identity["variant"])
        group = reused.setdefault(key, {"sha256": source["sha256"], "seed": identity["seed"],
                                        "paths": set(), "replicates": set(), "cases": []})
        if source["path"]:
            group["paths"].add(source["path"])
        group["replicates"].add(identity["replicate"])
        group["cases"].append(identity["path"])
    metadata["starting_input_reuse"] = [
        {"sha256": row["sha256"], "seed": row["seed"], "paths": sorted(row["paths"]),
         "replicates": sorted(row["replicates"]), "cases": row["cases"],
         "cross_replicate": len(row["replicates"]) > 1}
        for row in reused.values() if len(row["cases"]) > 1
    ]
    if not metadata["cases"]:
        raise ValueError("Study resolved to no wells")
    if not diagnostic and any(row["evidence"] == "open" for row in metadata["cases"]):
        (root / "study.json").write_text(canonical(metadata), encoding="utf-8")
        raise ValueError(f"Open inputs. Review coverage.json under {root} before requesting a diagnostic run")
    for identity in metadata["cases"]:
        directory = root / identity["path"]
        with (directory / "validation.log").open("x", encoding="utf-8") as log:
            status = subprocess.run([str(binary), "--validate", str(directory / "model.yaml"), "--capacity", str(capacity)],
                                    stdout=log, stderr=subprocess.STDOUT)
        if status.returncode:
            detail = (directory / "validation.log").read_text(encoding="utf-8")[-1500:].strip()
            raise ValueError(f"Native validation failed for {directory / 'model.yaml'}\n{detail}")
        with (directory / "validation.log").open(encoding="utf-8") as log:
            for line in log:
                if line.startswith("Chemistry layout "):
                    identity["chemistry_layout"] = json.loads(line.removeprefix("Chemistry layout "))
    manifest = canonical(metadata)
    (root / "study.json").write_text(manifest, encoding="utf-8")
    return PreparedStudy(study, root, binary, temporary_snapshots, digest(manifest.encode()))


@dataclass(frozen=True)
class PreparedStudy:
    study: WellStudy
    root: Path
    binary: Path
    temporary_snapshots: Path | None
    manifest_hash: str

    def _verified(self):
        root, binary = self.root, self.binary
        manifest = (root / "study.json").read_text(encoding="utf-8")
        if digest(manifest.encode()) != self.manifest_hash:
            raise ValueError("Study manifest changed after validation")
        metadata = json.loads(manifest)
        if fingerprint(binary) != metadata["binary_sha256"]:
            raise ValueError("Executable changed after validation")
        return metadata

    def execute(self):
        """Run the frozen cases in order and stream their results into a single study."""
        self._run(self._verified())
        return self.collect()

    def execute_case(self, index):
        """Execute one validated case on a worker. Call collect once all cases finish."""
        metadata = self._verified()
        if type(index) is not int or not 0 <= index < len(metadata["cases"]):
            raise ValueError("Choose a case index from the validated study")
        self._run(metadata, index)
        return self.root / metadata["cases"][index]["path"] / "case.json"

    def _run(self, metadata, index=None):
        from ..well_observations import observe_well, write_rows

        root, study, binary = self.root, self.study, self.binary
        capacity = metadata["capacity"]
        checkpoint_interval = metadata["checkpoint_interval"]
        temporary_snapshots = self.temporary_snapshots
        for i, (case, identity) in enumerate(zip(study.resolve(), metadata["cases"], strict=True)):
            if index is not None and i != index:
                continue
            directory = root / case.key
            path = directory / "model.yaml"
            if case.key != identity["path"] or digest(case.model.to_yaml().encode()) != identity["model_sha256"]:
                raise ValueError("Study changed after validation")
            if (digest(canonical(case.coverage).encode()) != identity["coverage_sha256"]
                    or fingerprint(directory / "coverage.json") != identity["coverage_sha256"]):
                raise ValueError("Study coverage changed after validation")
            if fingerprint(path) != identity["model_sha256"] or any(
                fingerprint(study.input_root / k) != v for k, v in identity["input_sha256"].items()
            ):
                raise ValueError("Frozen study inputs changed during execution")
            if temporary_snapshots is not None:
                (directory / "native").mkdir()
            storage = (tempfile.TemporaryDirectory(dir=temporary_snapshots, prefix="physicell-")
                       if temporary_snapshots is not None else nullcontext(directory))
            started = perf_counter()
            with storage as work:
                run = Path(work) / "native"
                command = [str(binary), str(path), "--run-dir", str(run), "--snapshots", "on",
                           "--snapshot-format", "compact", "--capacity", str(capacity)]
                if checkpoint_interval is not None:
                    command.extend(("--checkpoint", str(directory / "native" / "latest.pc"), "--checkpoint-interval", str(checkpoint_interval)))
                with (directory / "native.log").open("x", encoding="utf-8") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                analysis_start = perf_counter()
                result = _read_result(run, None)
                if temporary_snapshots is not None:
                    for event_log in run.glob("*.csv"):
                        shutil.copyfile(event_log, directory / "native" / event_log.name)
                dt = float(case.model.settings["overall"]["dt_diffusion"])
                frames = _assay_frames(result.snapshots, dt, round(study.observation.interval_min / dt),
                                       round(study.protocol.end_min / dt))
                observations = observe_well(study, case, directory, frames)
                del frames
            finished = perf_counter()
            performance = {"path": case.key, "wall_seconds": result.simulation_wall_seconds,
                           "cli_seconds": analysis_start - started, "analysis_seconds": finished - analysis_start,
                           "seconds_per_simulated_hour": result.simulation_wall_seconds * 60 / study.protocol.end_min,
                           "final_cells": result.cell_count}
            columns = list(dict.fromkeys(key for row in observations for key in row))
            table = directory / "predictions.csv"
            write_rows(table, observations, columns=columns)
            checksums = {path.name: fingerprint(path) for path in sorted(directory.glob("*.csv"))
                         if path.name != "predictions.csv"}
            receipt = {"study_sha256": self.manifest_hash, "predictions_sha256": fingerprint(table),
                       "tables_version": 2, "tables": checksums, "performance": performance}
            (directory / "case.json").write_text(canonical(receipt), encoding="utf-8")
            if index is not None:
                return

    def collect(self):
        """Check each worker receipt before publishing a complete study in manifest order."""
        from ..well_observations import write_rows

        metadata = self._verified()
        performance, tables, columns = [], [], {}
        for identity in metadata["cases"]:
            directory = self.root / identity["path"]
            case = check_case(self.root, identity, self.manifest_hash, required=True)
            table = directory / "predictions.csv"
            if fingerprint(table) != case["predictions_sha256"]:
                raise ValueError(f"Unmatched or changed case output at {directory}")
            performance.append(case["performance"])
            with table.open(newline="", encoding="utf-8") as stream:
                columns.update(dict.fromkeys(next(csv.reader(stream))))
            tables.append(table)

        def predictions():
            for table in tables:
                with table.open(newline="", encoding="utf-8") as stream:
                    yield from csv.DictReader(stream)

        result = self.root / "predictions.csv"
        write_rows(result, predictions(), columns=list(columns))
        write_rows(self.root / "runtime.csv", performance, columns=list(performance[0]))
        receipt = {"study_sha256": self.manifest_hash, "predictions_sha256": fingerprint(result)}
        (self.root / "complete.json").write_text(canonical(receipt), encoding="utf-8")
        return result
