"""Resolve a fixed-volume flat-well protocol into independently replayable native runs."""

from __future__ import annotations

import csv
import itertools
import math
import re
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .assay import FieldOfView, _assay_frames, _enabled, _steps
from .model import Domain, InitialConditions, Model
from .runner import _read_result
from .study_profiles import Evidence, Profile, canonical, digest, fingerprint, read_input, resolve_profiles

_NM = {"nM": 1, "uM": 1e3, "µM": 1e3, "μM": 1e3, "mM": 1e6}


@dataclass(frozen=True, kw_only=True)
class Well:
    name: str
    replicate: str
    doses_nM: Mapping[str, float]
    control: str

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name) or not self.replicate or not self.control
                or not self.doses_nM or any(isinstance(v, bool) or not math.isfinite(v) or v < 0
                                            for v in self.doses_nM.values())):
            raise ValueError("Require safe well IDs, replicate, control and nonnegative doses")


@dataclass(frozen=True, kw_only=True)
class Exchange:
    """All listed fields share one physical volume replacement. 'dose' selects the well's assignment."""

    time_min: float
    fraction: float
    fresh_nM: Mapping[str, float | str]

    def __post_init__(self):
        if (not math.isfinite(self.time_min) or self.time_min < 0 or not 0 < self.fraction <= 1
                or not self.fresh_nM or any(v != "dose" and (isinstance(v, bool) or not math.isfinite(v) or v < 0)
                                             for v in self.fresh_nM.values())):
            raise ValueError("Invalid time, replacement fraction or medium concentration")


@dataclass(frozen=True, kw_only=True)
class WellProtocol:
    name: str
    revision: str
    area_um2: float
    volumes_ml: tuple[float, ...]
    plated_cells: int
    treatment_min: float
    end_min: float
    exchanges: tuple[Exchange, ...]
    wells: tuple[Well, ...]
    evidence: Evidence
    positions: str | None = None
    mesh_xy: tuple[int, int] = (1, 1)
    mixing: str = "vertically_mixed"

    def __post_init__(self):
        if not self.name or not self.revision or self.mixing != "vertically_mixed":
            raise ValueError("Declare a versioned, vertically mixed fixed-volume well")
        if (not self.volumes_ml or len(set(self.volumes_ml)) != len(self.volumes_ml)
                or not all(math.isfinite(v) and v > 0 for v in (*self.volumes_ml, self.area_um2, self.end_min))
                or type(self.plated_cells) is not int or self.plated_cells < 0
                or len(self.mesh_xy) != 2 or not all(type(v) is int and v > 0 for v in self.mesh_xy)):
            raise ValueError("Invalid volume range, area, horizon, initial count or mesh")
        times = [event.time_min for event in self.exchanges]
        if times != sorted(set(times)) or self.treatment_min not in times or times[-1] >= self.end_min:
            raise ValueError("Supply ordered, batched exchanges including treatment and before the endpoint")
        by_name = {w.name: w for w in self.wells}
        if not by_name or len(by_name) != len(self.wells):
            raise ValueError("Require unique well identities")
        fields = {k for event in self.exchanges for k, v in event.fresh_nM.items() if v == "dose"}
        for well in self.wells:
            control = by_name.get(well.control)
            if (control is None or control.replicate != well.replicate or control.control != control.name
                    or any(control.doses_nM.values()) or fields != well.doses_nM.keys()):
                raise ValueError(f"{well.name} needs a matched zero-dose control and a dose for every assigned field")

    @classmethod
    def read(cls, data):
        return cls(**{**data, "volumes_ml": tuple(data["volumes_ml"]),
                      "mesh_xy": tuple(data.get("mesh_xy", (1, 1))),
                      "exchanges": tuple(Exchange(**x) for x in data["exchanges"]),
                      "wells": tuple(Well(**x) for x in data["wells"]), "evidence": Evidence(**data["evidence"])})


@dataclass(frozen=True, kw_only=True)
class ObservationPlan:
    revision: str
    interval_min: float
    phase_codes: Mapping[str, int]
    bins: Mapping[str, tuple[str, ...]]
    metrics: tuple[str, ...]
    holdouts: tuple[str, ...]
    evidence: Evidence
    bands: Mapping[str, float] = field(default_factory=dict)
    fields: tuple[FieldOfView, ...] = ()
    cell_readouts: tuple[str, ...] = ()
    phase_lag_min: float = 0
    death_lag_min: float = 0
    excluded_ids: tuple[int, ...] = ()
    sampling: str = "pre_exchange"
    reporter: Mapping | None = None
    density: Mapping | None = None
    sisters: Mapping | None = None
    daughter_followup: Mapping | None = None

    def __post_init__(self):
        names = [view.name for view in self.fields]
        assigned = [phase for values in self.bins.values() for phase in values]
        if (not self.revision or self.sampling != "pre_exchange" or not self.metrics
                or len(set(names)) != len(names) or "well" in names or len(assigned) != len(set(assigned))
                or set(assigned) != set(self.phase_codes) or len(set(self.phase_codes.values())) != len(assigned)
                or "S" not in self.phase_codes or not self.bins):
            raise ValueError("Provide unique fields and reporter bins covering each distinct cycle phase including S")
        if (not math.isfinite(self.interval_min) or self.interval_min <= 0 or not self.bands.keys() <= set(self.metrics)
                or any(not math.isfinite(v) or v < 0 for v in (self.phase_lag_min, self.death_lag_min, *self.bands.values()))):
            raise ValueError("Invalid observation clock, delays or tolerance band")
        if self.density and not self.fields or self.sisters and not self.density:
            raise ValueError("Maternal matching needs density measurements in declared image fields")
        if self.reporter:
            ranges = sorted(self.reporter["ranges"].values())
            if (self.phase_lag_min or set(self.reporter["ranges"]) != set(self.bins)
                    or any(len(b) != 2 or not b[0] < b[1] for b in ranges)
                    or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))):
                raise ValueError("Use disjoint calibrated reporter bins or a phase proxy with lag")

    @classmethod
    def read(cls, data):
        return cls(**{**data, "fields": tuple(FieldOfView(**x) for x in data.get("fields", ())),
                      "evidence": Evidence(**data["evidence"]),
                      "bins": {k: tuple(v) for k, v in data["bins"].items()},
                      **{k: tuple(data.get(k, ())) for k in ("cell_readouts", "metrics", "holdouts", "excluded_ids")}})


@dataclass(frozen=True)
class ResolvedWell:
    model: Model
    well: Well
    volume_ml: float
    variant: int
    seed: int
    coverage: dict
    inputs: dict

    @property
    def key(self):
        return f"variant-{self.variant:03d}/{self.well.name}/seed-{self.seed}"


@dataclass(frozen=True, kw_only=True)
class WellStudy:
    """Protocol and model sources only. The scorer receives observations after simulation."""

    protocol: WellProtocol
    cell: Profile
    compound: Profile
    condition: Profile
    observation: ObservationPlan
    seeds: tuple[int, ...]
    inventories: Mapping[str, str]
    input_root: Path = Path(".")
    files: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path):
        path = Path(path).resolve(strict=True)
        root = path.parent
        data = read_input(path)
        if data.pop("schema_version") != 1:
            raise ValueError("Unsupported study schema")
        files = {path.name: fingerprint(path)}
        for key, parser in (("protocol", WellProtocol.read), ("cell", Profile.read), ("compound", Profile.read),
                            ("condition", Profile.read), ("observation", ObservationPlan.read)):
            doc = data[key]
            if isinstance(doc, str):
                files[doc] = fingerprint(root / doc)
                doc = read_input(root / doc)
            data[key] = parser(doc)
        return cls(**data, files=files, input_root=root)

    def __post_init__(self):
        if (not self.seeds or len(set(self.seeds)) != len(self.seeds)
                or any(type(s) is not int or not 0 <= s < 2**64 for s in self.seeds)):
            raise ValueError("Expected unique unsigned 64-bit seeds")
        if set(self.observation.holdouts) - {w.name for w in self.protocol.wells}:
            raise ValueError("Unknown reserved well")
        if not self.inventories or len(set(self.inventories.values())) != len(self.inventories):
            raise ValueError("Assign one distinct material inventory to each monitored bath species")

    def _inputs(self):
        files = dict(self.files)
        for name, checksum in files.items():
            if fingerprint(self.input_root / name) != checksum:
                raise ValueError(f"Study input changed after loading: {name}")
        if name := self.protocol.positions:
            path = self.input_root / name
            files[name] = fingerprint(path)
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows = csv.reader(stream)
                if next(rows)[:4] != ["x", "y", "z", "type"] or sum(bool(row) for row in rows) != self.protocol.plated_cells:
                    raise ValueError("Plated count or positions header does not match the protocol")
        return files

    def resolve(self):
        p, plan = self.protocol, self.observation
        files = self._inputs()
        combinations = itertools.product(resolve_profiles(self.cell, self.compound, self.condition), p.volumes_ml)
        for variant, ((settings, coverage), volume) in enumerate(combinations):
            overall = settings["overall"]
            if overall.get("time_units") != "min" or overall.get("space_units") not in ("micron", "um", "µm"):
                raise ValueError("Study clocks use minutes and distances use microns")
            dt = float(overall["dt_diffusion"])
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("Expected positive diffusion clock")
            duration = _steps(p.end_min, dt, "Horizon")
            sample = _steps(plan.interval_min, dt, "Image interval")
            if not sample or duration % sample:
                raise ValueError("Image interval must divide the horizon")
            for event in p.exchanges:
                _steps(event.time_min, plan.interval_min, "Exchange image")
            fields = {v["name"]: v for v in settings["microenvironment_setup"]["substrates"]}
            if not self.inventories.keys() <= fields.keys():
                raise ValueError("An inventory refers to a missing substrate")
            for k, v in fields.items():
                if v.get("units") not in _NM or any(_enabled(face.get("enabled", False)) for face in (
                    v.get("Dirichlet_boundary_condition", {}), *v.get("Dirichlet_options", ())
                )):
                    raise ValueError(f"Supply concentration units and a closed domain for {k}")
                if k in self.inventories and float(v.get("physical_parameter_set", {}).get("decay_rate", 0)):
                    raise ValueError("Resolve clearance as a measured sink for inventoried compounds")
            for insertion in settings.get("cell_insertions", ()):
                name = insertion["positions"]
                files[name] = fingerprint(self.input_root / name)
            if not p.positions and len(settings["cell_definitions"]) != 1 and p.plated_cells:
                raise ValueError("Specify positions for mixed plating")
            side = math.sqrt(p.area_um2)
            depth = volume * 1e12 / p.area_um2
            domain = Domain(x_min=0, x_max=side, y_min=0, y_max=side, z_min=-depth/2, z_max=depth/2,
                            dx=side/p.mesh_xy[0], dy=side/p.mesh_xy[1], dz=depth, use_2d=True)
            initial = InitialConditions(positions=p.positions) if p.positions else InitialConditions(cells_per_type=p.plated_cells)
            for well, seed in itertools.product(p.wells, self.seeds):
                model = Model(settings=settings, domain=domain, initial_conditions=initial, input_root=self.input_root,
                              track_lineage=True, seed=seed)
                model.duration = (duration - 0.5) * dt
                model.settings["save"] = {"full_data": {"enable": True, "interval": plan.interval_min}}
                schedule = model.settings["medium_schedule"] = []
                for exchange in p.exchanges:
                    if exchange.fresh_nM.keys() != fields.keys():
                        raise ValueError("Each physical exchange needs a fresh concentration for every field")
                    for name, value in exchange.fresh_nM.items():
                        dose = well.doses_nM[name] if value == "dose" else value
                        schedule.append({"time": exchange.time_min, "substrate": name, "fraction": exchange.fraction,
                                         "concentration": dose / _NM[fields[name]["units"]]})
                from .well_material import inventory_weights
                inventory_weights(model, self.inventories)
                evidence = dict(coverage)
                if any(x.evidence.status not in {"measured", "derived"} for x in (p, plan)):
                    evidence["status"] = "open"
                yield ResolvedWell(model, well, volume, variant, seed, evidence, dict(files))

    def run(self, output, *, executable, backend, revision, capacity, diagnostic=False, checkpoint_interval=None):
        """Validate all native inputs before advancing a well. Diagnostic runs retain every open assumption."""
        from .well_observations import observe_well, write_rows

        root = Path(output).resolve()
        binary = Path(executable).resolve(strict=True)
        if not backend or not revision or type(capacity) is not int or capacity < max(1, self.protocol.plated_cells):
            raise ValueError("Record backend, revision and sufficient native capacity")
        if checkpoint_interval is not None and (not math.isfinite(checkpoint_interval) or checkpoint_interval <= 0):
            raise ValueError("Invalid checkpoint clock")
        cases = list(self.resolve())
        root.mkdir(parents=True)
        metadata = {"schema_version": 1, "protocol": asdict(self.protocol), "observation": asdict(self.observation),
                    "seeds": self.seeds, "inventories": self.inventories, "diagnostic": diagnostic,
                    "binary_sha256": fingerprint(binary), "backend": backend, "revision": revision,
                    "capacity": capacity, "checkpoint_interval": checkpoint_interval, "cases": []}
        for case in cases:
            directory = root / case.key
            directory.mkdir(parents=True)
            model = case.model.to_yaml()
            (directory / "model.yaml").write_text(model, encoding="utf-8")
            (directory / "coverage.json").write_text(canonical(case.coverage), encoding="utf-8")
            metadata["cases"].append({"path": case.key, "well": case.well.name, "variant": case.variant,
                                      "volume_ml": case.volume_ml, "seed": case.seed, "input_sha256": case.inputs,
                                      "model_sha256": digest(model.encode()), "coverage_sha256":
                                      fingerprint(directory / "coverage.json"), "evidence": case.coverage["status"]})
        manifest = canonical(metadata)
        (root / "study.json").write_text(manifest, encoding="utf-8")
        if not diagnostic and any(case.coverage["status"] == "open" for case in cases):
            raise ValueError(f"Open inputs. Review coverage.json under {root} before requesting a diagnostic run")
        for case in cases:
            directory = root / case.key
            with (directory / "validation.log").open("x", encoding="utf-8") as log:
                subprocess.run([str(binary), "--validate", str(directory / "model.yaml")],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
        observations, performance = [], []
        for case, identity in zip(cases, metadata["cases"], strict=True):
            directory = root / case.key
            run = directory / "native"
            path = directory / "model.yaml"
            if fingerprint(path) != identity["model_sha256"] or any(
                fingerprint(self.input_root / k) != v for k, v in case.inputs.items()
            ):
                raise ValueError("Frozen study inputs changed during execution")
            command = [str(binary), str(path), "--run-dir", str(run), "--snapshots", "on",
                       "--snapshot-format", "compact", "--capacity", str(capacity)]
            if checkpoint_interval is not None:
                command.extend(("--checkpoint", str(run / "latest.pc"), "--checkpoint-interval", str(checkpoint_interval)))
            with (directory / "native.log").open("x", encoding="utf-8") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            result = _read_result(run, None)
            dt = float(case.model.settings["overall"]["dt_diffusion"])
            frames = _assay_frames(result.snapshots, dt, round(self.observation.interval_min / dt),
                                   round(self.protocol.end_min / dt))
            observations.extend(observe_well(self, case, directory, frames))
            performance.append({"path": case.key, "wall_seconds": result.simulation_wall_seconds,
                                "seconds_per_simulated_hour": result.simulation_wall_seconds * 60 / self.protocol.end_min,
                                "final_cells": result.cell_count})
        write_rows(root / "predictions.csv", observations)
        write_rows(root / "runtime.csv", performance)
        receipt = {"study_sha256": digest(manifest.encode()), "predictions_sha256": fingerprint(root / "predictions.csv")}
        (root / "complete.json").write_text(canonical(receipt), encoding="utf-8")
        return root / "predictions.csv"


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--checkpoint-interval", type=float)
    parser.add_argument("--diagnostic", action="store_true", help="Allow explicitly labeled provisional inputs")
    args = parser.parse_args()
    result = WellStudy.from_yaml(args.study).run(args.output, executable=args.executable, backend=args.backend,
        revision=args.revision, capacity=args.capacity, diagnostic=args.diagnostic,
        checkpoint_interval=args.checkpoint_interval)
    print(result)


if __name__ == "__main__":
    main()
