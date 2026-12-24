"""Resolve a fixed-volume flat-well protocol into independently replayable native runs."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .assay import FieldOfView, _enabled, _steps, _validate_seeds
from .composition.sources import resolve_input
from .config import InlinePositions
from .config_schema import validate_config
from .experiment_setup import environment_settings, numerical_settings
from .experiments.execution import PreparedStudy as PreparedStudy
from .experiments.execution import prepare_study
from .extracellular import ExtracellularChemistry
from .fluid import LiquidEvent, LiquidFlow, SurfaceGas, WellFluid
from .founders import (
    AsynchronousPlate,
    FounderMaterialization,
    FounderPlan,
    _derived_seed,
    materialize_founder_csv,
)
from .model import Domain, InitialConditions, Model, _resolve_filename
from .plate import PlateSurface, PlateWash
from .plating import CellPlate, plate_input
from .study_profiles import Evidence, Profile, canonical, digest, fingerprint, read_input, resolve_profiles
from .well_geometry import WellGeometry
from .well_summary import SummaryPlan
from .withdrawal import WithdrawalObservation

_NM = {"nM": 1, "uM": 1e3, "µM": 1e3, "μM": 1e3, "mM": 1e6}


@dataclass(frozen=True, kw_only=True)
class Well:
    name: str
    replicate: str
    doses_nM: Mapping[str, float]
    control: str

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name) or not self.replicate or not self.control
                or not self.doses_nM or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                            or not math.isfinite(v) or v < 0
                                            for v in self.doses_nM.values())):
            raise ValueError("Require safe well IDs, replicate, control and nonnegative doses")


@dataclass(frozen=True, kw_only=True)
class Exchange:
    """All listed fields share one physical volume replacement. 'dose' selects the well's assignment."""

    time_min: float
    fraction: float
    fresh_nM: Mapping[str, float | str] = field(default_factory=dict)
    action: str = "replace"

    def __post_init__(self):
        if (not math.isfinite(self.time_min) or self.time_min < 0 or not 0 < self.fraction <= 1
                or self.action not in ("replace", "return") or (self.action == "replace") != bool(self.fresh_nM)
                or any(v != "dose" and (isinstance(v, bool)
                    or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0)
                    for v in self.fresh_nM.values())):
            raise ValueError("Invalid time, replacement fraction or medium concentration")


def _read_positions(value, plates):
    value = plate_input(value, plates)
    if isinstance(value, Mapping) and "distribution" in value:
        return AsynchronousPlate.read(value)
    if isinstance(value, Mapping):
        return InlinePositions(**value)
    return value


def _validate_positions(value):
    if value is not None and not isinstance(value, (InlinePositions, CellPlate, AsynchronousPlate)) and (
        not isinstance(value, str) or not value.strip()
    ):
        raise ValueError("Positions require a nonempty path or inline CSV")


@dataclass(frozen=True, kw_only=True)
class ReplicateInput:
    """Optional starting positions and simulation seeds for one biological replicate."""

    positions: str | InlinePositions | CellPlate | AsynchronousPlate | None = None
    seeds: tuple[int, ...] | None = None

    def __post_init__(self):
        _validate_positions(self.positions)
        if self.seeds is not None:
            _validate_seeds(self.seeds)

    @classmethod
    def read(cls, data, *, plates=None):
        return cls(**{**data, "positions": _read_positions(data.get("positions"), plates),
                      "seeds": tuple(data["seeds"]) if data.get("seeds") is not None else None})


@dataclass(frozen=True, kw_only=True)
class CellInsertion:
    """Introduce the ordered cells from a named plate or a native positions CSV."""

    time_min: float
    positions: str | CellPlate

    def __post_init__(self):
        if type(self.time_min) not in (int, float) or not math.isfinite(self.time_min) or self.time_min < 0:
            raise ValueError("Insertion time_min must be finite and nonnegative")
        if isinstance(self.positions, CellPlate):
            if not self.positions.cells:
                raise ValueError("A scheduled plate must contain cells")
        elif not isinstance(self.positions, str) or not self.positions.strip():
            raise ValueError("A scheduled insertion needs a named plate or a positions CSV")

    @classmethod
    def read(cls, data, *, plates=None):
        return cls(**{**data, "positions": plate_input(data["positions"], plates)})

    def settings(self):
        if isinstance(self.positions, CellPlate):
            return {"time": self.time_min, **asdict(self.positions)}
        return {"time": self.time_min, "positions": self.positions}


@dataclass(frozen=True, kw_only=True)
class GasTransfer:
    """Exchange with a gas reservoir at the free surface of a vertically mixed well."""

    substrate: str
    equilibrium_nM: float
    velocity_um_per_min: float
    interval_min: float

    def __post_init__(self):
        if (not self.substrate or self.interval_min <= 0 or any(
                isinstance(value, bool) or not math.isfinite(value) or value < 0
                for value in (self.equilibrium_nM, self.velocity_um_per_min, self.interval_min))):
            raise ValueError("Invalid gas transfer parameters")

    def fraction(self, depth_um):
        return -math.expm1(-self.velocity_um_per_min * self.interval_min / depth_um)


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
    initial_nM: Mapping[str, float] | None = None
    replicate_inputs: Mapping[str, ReplicateInput] = field(default_factory=dict)
    positions: str | InlinePositions | CellPlate | AsynchronousPlate | None = None
    mesh_xy: tuple[int, int] = (1, 1)
    mixing: str = "vertically_mixed"
    gas_transfer: tuple[GasTransfer, ...] = ()
    founders: FounderPlan | None = None
    track_medium: bool = False
    cell_insertions: tuple[CellInsertion, ...] | None = None
    plate_washes: tuple[PlateWash, ...] = ()
    plate_surface: PlateSurface | None = None
    liquid_events: tuple[LiquidEvent, ...] = ()
    liquid_layers: int = 1
    surface_gases: tuple[SurfaceGas, ...] = ()
    geometry: WellGeometry | None = None
    circulation: tuple[LiquidFlow, ...] = ()
    extracellular_chemistry: ExtracellularChemistry | None = None

    def __post_init__(self):
        _validate_positions(self.positions)
        if (not self.name or not self.revision or type(self.liquid_layers) is not int or self.liquid_layers < 1
                or self.mixing != ("vertically_mixed" if self.liquid_layers == 1 else "depth_resolved")):
            raise ValueError("Declare a versioned well with matching mixing and liquid_layers")
        if self.gas_transfer and self.surface_gases:
            raise ValueError("Choose one gas boundary per well")
        if not all(isinstance(g, SurfaceGas) for g in self.surface_gases):
            raise ValueError("Expected SurfaceGas inputs")
        if (not self.volumes_ml or len(set(self.volumes_ml)) != len(self.volumes_ml)
                or not all(math.isfinite(v) and v > 0 for v in (*self.volumes_ml, self.area_um2, self.end_min))
                or type(self.plated_cells) is not int or self.plated_cells < 0
                or len(self.mesh_xy) != 2 or not all(type(v) is int and v > 0 for v in self.mesh_xy)):
            raise ValueError("Invalid volume range, area, horizon, initial count or mesh")
        if (not all(isinstance(gas, GasTransfer) for gas in self.gas_transfer)
                or len({gas.substrate for gas in self.gas_transfer}) != len(self.gas_transfer)):
            raise ValueError("Declare at most one gas transfer law per substrate")
        if self.plate_surface is not None and not isinstance(self.plate_surface, PlateSurface):
            raise ValueError("Expected PlateSurface")
        if self.cell_insertions is not None and any(
                not isinstance(event, CellInsertion) or event.time_min >= self.end_min for event in self.cell_insertions):
            raise ValueError("Scheduled cell additions must occur before the protocol endpoint")
        if self.founders is not None and not isinstance(self.founders, FounderPlan):
            raise ValueError("Founder inputs must be a FounderPlan")
        if self.extracellular_chemistry is not None and not isinstance(self.extracellular_chemistry, ExtracellularChemistry):
            raise ValueError("Expected ExtracellularChemistry")
        if self.geometry is not None:
            if not isinstance(self.geometry, WellGeometry):
                raise ValueError("Expected WellGeometry")
            if self.geometry.shape == "disk" and not math.isclose(
                    math.pi * self.geometry.radius_um**2, self.area_um2, rel_tol=1e-8):
                raise ValueError("Disk area disagrees with protocol area_um2")
            if self.geometry.shape == "measured" and len(self.geometry.depths_um) != math.prod(self.mesh_xy):
                raise ValueError("Measured map size disagrees with mesh_xy")
        if not all(isinstance(link, LiquidFlow) for link in self.circulation):
            raise ValueError("Expected LiquidFlow")
        times = [event.time_min for event in self.exchanges]
        physical = [event.time for event in self.liquid_events]
        if (physical != sorted(set(physical)) or set(physical) & set(times) or
                any(t >= self.end_min for t in physical)):
            raise ValueError("Well fluid times must be ordered, in range and distinct from exchanges")
        withdrawals = times + [event.time for event in self.liquid_events if event.withdraw_ml]
        if not all(isinstance(w, PlateWash) and w.time in withdrawals for w in self.plate_washes):
            raise ValueError("Each plate wash needs a matching medium intervention")
        if type(self.track_medium) is not bool:
            raise ValueError("track_medium must be a boolean")
        if self.gas_transfer and any(e.action == "return" for e in self.exchanges):
            raise ValueError("Sample return and a composed mixed gas schedule require distinct operations")
        if (times != sorted(set(times)) or (times and (self.treatment_min not in times or times[-1] >= self.end_min))
                or not math.isfinite(self.treatment_min) or not 0 <= self.treatment_min < self.end_min):
            raise ValueError("Supply ordered, batched exchanges including treatment and before the endpoint")
        by_name = {w.name: w for w in self.wells}
        if not by_name or len(by_name) != len(self.wells):
            raise ValueError("Require unique well identities")
        replicates = {well.replicate for well in self.wells}
        if any(not isinstance(name, str) or not name for name in self.replicate_inputs):
            raise ValueError("Replicate input IDs must be nonempty strings")
        if set(self.replicate_inputs) - replicates:
            raise ValueError(f"Unknown replicate inputs: {sorted(set(self.replicate_inputs) - replicates)}")
        if any(not isinstance(value, ReplicateInput) for value in self.replicate_inputs.values()):
            raise ValueError("Replicate inputs must be ReplicateInput records")
        if self.initial_nM is not None and (not self.initial_nM or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            for value in self.initial_nM.values()
        )):
            raise ValueError("Pre-dose concentrations must be a nonempty map of finite nonnegative nM values")
        fields = {k for event in self.exchanges for k, v in event.fresh_nM.items() if v == "dose"}
        for well in self.wells:
            control = by_name.get(well.control)
            vehicle_only = not any(well.doses_nM.values()) and all(e.action == "return" for e in self.exchanges)
            if (control is None or control.replicate != well.replicate or control.control != control.name
                    or any(control.doses_nM.values()) or (not vehicle_only and fields != well.doses_nM.keys())):
                raise ValueError(f"{well.name} needs a matched zero-dose control and a dose for every assigned field")

    @classmethod
    def read(cls, data, *, plates=None):
        return cls(**{**data, "positions": _read_positions(data.get("positions"), plates),
                      "volumes_ml": tuple(data["volumes_ml"]),
                      "mesh_xy": tuple(data.get("mesh_xy", (1, 1))),
                      "gas_transfer": tuple(GasTransfer(**x) for x in data.get("gas_transfer", ())),
                      "surface_gases": tuple(SurfaceGas.read(g) for g in data.get("surface_gases", ())),
                      "geometry": WellGeometry.read(data["geometry"]) if data.get("geometry") else None,
                      "circulation": tuple(LiquidFlow.read(f) for f in data.get("circulation", ())),
                      "extracellular_chemistry": ExtracellularChemistry.read(data["extracellular_chemistry"])
                      if data.get("extracellular_chemistry") else None,
                      "liquid_events": tuple(LiquidEvent.read(x) for x in data.get("liquid_events", ())),
                      "plate_surface": PlateSurface.read(data["plate_surface"]) if data.get("plate_surface") else None,
                      "plate_washes": tuple(PlateWash.read(x) for x in data.get("plate_washes", ())),
                      "exchanges": tuple(Exchange(**x) for x in data["exchanges"]),
                      "wells": tuple(Well(**x) for x in data["wells"]), "evidence": Evidence(**data["evidence"]),
                      "cell_insertions": tuple(CellInsertion.read(x, plates=plates) for x in data["cell_insertions"])
                      if data.get("cell_insertions") is not None else None,
                      "founders": FounderPlan.read(data["founders"]) if data.get("founders") is not None else None,
                      "replicate_inputs": {name: ReplicateInput.read(value, plates=plates)
                                           for name, value in data.get("replicate_inputs", {}).items()}})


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
    local_field_substrates: tuple[str, ...] = ()
    transition_readouts: tuple[str, ...] = ()
    phase_lag_min: float = 0
    death_lag_min: float = 0
    excluded_ids: tuple[int, ...] = ()
    sampling: str = "pre_exchange"
    reporter: Mapping | None = None
    density: Mapping | None = None
    sisters: Mapping | None = None
    daughter_followup: Mapping | None = None
    withdrawal: WithdrawalObservation | None = None
    mode: str = "whole_well"
    sample_times_min: tuple[float, ...] = ()
    exchange_sides: Mapping[float, str] = field(default_factory=dict)
    carry_exchange_cells: bool = False
    baseline_rule: str = "treatment_pre"
    baseline_frames: int | None = None
    field_weights: Mapping[str, float] = field(default_factory=dict)
    count_denominator: str = "live_cells"
    phase_denominator: str = "live_cells"
    summary: SummaryPlan | None = None
    flux_output: str = "all"

    def requested_flux_columns(self):
        names = {*self.cell_readouts, *self.transition_readouts}
        if self.summary:
            names.update(self.summary.columns)
        if self.reporter:
            names.update((self.reporter["nuclear"], self.reporter["ring"]))
            names.update((self.reporter.get("volume_columns") or {}).values())
        if rule := self.withdrawal:
            names.update((*rule.viability_minima, *rule.energy_minima, *rule.panel, rule.progress_column))
        return sorted(n for n in names if n.startswith(("chemical_rate_", "chemical_extent_")))

    def __post_init__(self):
        if self.flux_output not in ("all", "well"):
            raise ValueError("Choose all or well for flux_output")
        if self.summary is not None:
            self.summary.validate(self)
        if (isinstance(self.transition_readouts, str)
                or any(not isinstance(c, str) or not c for c in self.transition_readouts)
                or len(set(self.transition_readouts)) != len(self.transition_readouts)):
            raise ValueError("Choose distinct scalar transition readouts")
        if (isinstance(self.local_field_substrates, str)
                or any(not isinstance(name, str) or not name for name in self.local_field_substrates)
                or len(set(self.local_field_substrates)) != len(self.local_field_substrates)):
            raise ValueError("Choose distinct named local-field substrates")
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
        if self.mode not in {"whole_well", "sampled_fields"}:
            raise ValueError("Observation mode must be whole_well or sampled_fields")
        if self.mode == "sampled_fields" and any(
                name == "sampled" or "/" in name or "\\" in name for name in names):
            raise ValueError("Use field names without path separators or the reserved name sampled")
        if self.mode == "sampled_fields" and not self.fields:
            raise ValueError("Sampled-field observations require explicit half-open fields")
        if (any(not math.isfinite(t) or t < 0 for t in self.sample_times_min)
                or any(b <= a for a, b in zip(self.sample_times_min, self.sample_times_min[1:]))):
            raise ValueError("Exposure-relative sample times must be finite, nonnegative and strictly increasing")
        if type(self.carry_exchange_cells) is not bool or self.carry_exchange_cells and self.mode != "sampled_fields":
            raise ValueError("Cell carry-forward requires sampled_fields and a boolean setting")
        if self.baseline_rule == "first_frames":
            if self.mode != "sampled_fields" or type(self.baseline_frames) is not int or self.baseline_frames < 1:
                raise ValueError("first_frames requires sampled_fields and a positive baseline_frames count")
        elif self.baseline_rule not in {"treatment_pre", "pre_dose_mean"} or self.baseline_frames is not None:
            raise ValueError("Use treatment_pre, pre_dose_mean or first_frames with baseline_frames")
        if (self.count_denominator not in {"live_cells", "visible_nuclei"}
                or self.phase_denominator not in {"live_cells", "visible_nuclei", "classified_nuclei"}):
            raise ValueError("Choose explicit count and phase denominators")
        if set(self.field_weights) - set(names) or any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in self.field_weights.values()
        ):
            raise ValueError("Field weights must be positive finite values for declared fields")
        if any(side not in {"pre_exchange", "post_exchange"} for side in self.exchange_sides.values()):
            raise ValueError("Exchange sides must be pre_exchange or post_exchange")
        if set(map(float, self.exchange_sides)) - set(self.sample_times_min):
            raise ValueError("Declare an exchange side only for a requested sample time")
        if self.density and not self.fields or self.sisters and not self.density:
            raise ValueError("Maternal matching needs density measurements in declared image fields")
        if self.reporter:
            if self.phase_lag_min:
                raise ValueError("A calibrated reporter cannot also use a phase proxy lag")
            volumes = self.reporter.get("volume_columns")
            if volumes is not None and (
                not isinstance(volumes, Mapping) or set(volumes) != {"nuclear", "ring"}
                or any(not isinstance(v, str) or not v for v in volumes.values())
            ):
                raise ValueError("Reporter volume_columns requires nuclear and ring snapshot column names")
            if "threshold" in self.reporter:
                labels = self.reporter.get("threshold_bins", {})
                if (not math.isfinite(self.reporter["threshold"])
                        or set(labels) != {"below", "at_or_above"}
                        or set(labels.values()) != set(self.bins)):
                    raise ValueError("Threshold reporter requires a finite threshold and two phase-bin labels")
            else:
                ranges = sorted(self.reporter["ranges"].values())
                if (set(self.reporter["ranges"]) != set(self.bins)
                        or any(len(b) != 2 or not b[0] < b[1] for b in ranges)
                        or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))):
                    raise ValueError("Use disjoint calibrated reporter bins or a phase proxy with lag")

    @classmethod
    def read(cls, data):
        if data.get("summary") is not None:
            data = {**data, "summary": SummaryPlan.read(data["summary"])}
        if data.get("withdrawal") is not None:
            data = {**data, "withdrawal": WithdrawalObservation(**data["withdrawal"])}
        if isinstance(data.get("transition_readouts"), str):
            raise ValueError("Transition readouts must be a sequence of column names")
        if isinstance(data.get("local_field_substrates"), str):
            raise ValueError("Local-field substrates must be a sequence of field names")
        return cls(**{**data, "fields": tuple(FieldOfView.read(x) for x in data.get("fields", ())),
                      "evidence": Evidence(**data["evidence"]),
                      "bins": {k: tuple(v) for k, v in data["bins"].items()},
                      "sample_times_min": tuple(data.get("sample_times_min", ())),
                      **{k: tuple(data.get(k, ())) for k in ("cell_readouts", "local_field_substrates",
                                                               "transition_readouts", "metrics", "holdouts",
                                                               "excluded_ids")}})


@dataclass(frozen=True)
class ResolvedWell:
    model: Model
    well: Well
    volume_ml: float
    variant: int
    seed: int
    positions: str | None
    plated_cells: int
    plating_sha256: str | None
    coverage: dict
    inputs: dict
    founders: tuple[FounderMaterialization, ...] = ()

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
    environment: Mapping | None = None
    numerics: Mapping | None = None
    pathways: Mapping = field(default_factory=dict)
    input_root: Path = Path(".")
    files: Mapping[str, str] = field(default_factory=dict)
    additional_profiles: tuple[Profile, ...] = ()

    def with_parameters(self, changes, *, reason):
        """Apply independent numerical interventions in the parameters' declared units."""
        if not changes:
            return self
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Record the reason for the intervention")
        profiles = (self.cell, self.compound, self.condition, *self.additional_profiles)
        records = {k: v for profile in profiles for k, v in profile.parameters.items()}
        updated = {}
        evidence = Evidence(status="synthetic", source=reason, condition=self.protocol.name,
                            method="Explicit parameter intervention", uncertainty="Exploratory value",
                            conversion="Values provided in the original units")
        for name, setting in changes.items():
            if name not in records:
                raise ValueError(f"Unknown parameter {name} for {self.compound.name} and {self.condition.name}")
            if not isinstance(setting, (list, tuple)) or len(setting) != 2:
                raise ValueError(f"Expected [value, units] for {name}")
            value, units = setting
            if units != records[name].units:
                raise ValueError(f"Unit conflict for {name}, expected {records[name].units}")
            updated[name] = replace(records[name], values=(value,), evidence=evidence)
        overlay = Profile(name=f"intervention-{len(self.additional_profiles)}", revision="1",
                          evidence=evidence, settings={}, parameters=updated,
                          replaces=tuple(f"parameters/{key}" for key in updated))
        return replace(self, additional_profiles=(*self.additional_profiles, overlay))

    def with_profile(self, path):
        """Apply one more versioned settings fragment after the three base profiles."""
        source, record = resolve_input(path)
        profile = Profile.from_yaml(record)
        files = dict(self.files)
        checksum = fingerprint(source)
        if files.setdefault(str(source), checksum) != checksum:
            raise ValueError(f"Study input changed after loading: {source}")
        return replace(self, files=files, additional_profiles=(*self.additional_profiles, profile))

    def write_yaml(self, path):
        """Save an imported study for the standard runner. Keep the original input files pinned."""
        import yaml

        path = Path(path)
        data = asdict(self, dict_factory=lambda items: {k: v for k, v in items if v is not None})
        root = data.pop("input_root").resolve()
        files = data.pop("files")
        if root != path.parent.resolve():
            files = {str(root / key): sha for key, sha in files.items()}
            protocol = data["protocol"]
            for record in (protocol, *protocol["replicate_inputs"].values(), *protocol.get("cell_insertions", ())):
                if isinstance(record.get("positions"), str):
                    record["positions"] = str(root / record["positions"])
            if founders := protocol.get("founders"):
                if "table" in founders:
                    founders["table"] = str(root / founders["table"])
                founders["scheduled_outputs"] = {str(root / k): v for k, v in founders["scheduled_outputs"].items()}
            if environment := data.get("environment"):
                _resolve_filename(environment.get("options", {}).get("initial_condition"), root)
                for key in ("matrix", "vascular_supply"):
                    _resolve_filename(environment.get(key), root, key="geometry")
            for profile in (data["cell"], data["compound"], data["condition"], *data["additional_profiles"]):
                for insertion in profile["settings"].get("cell_insertions", ()):
                    if "positions" in insertion:
                        insertion["positions"] = str(root / insertion["positions"])
        with path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump({"schema_version": 1, **data, "input_sha256": files}, stream, sort_keys=False)
        return path

    @classmethod
    def from_yaml(cls, path):
        path, source_file = resolve_input(path)
        if path.is_dir():
            files = [p for p in (path / "experiment.yaml", path / "study.yaml") if p.is_file()]
            if len(files) != 1:
                raise ValueError(f"Expected one experiment.yaml or study.yaml in {path}, or pass a file")
            path, = files
            source_file = path
        root = path.parent
        nodes = {}
        shared = {"plates": {}, "environment": None, "numerics": None, "pathways": None}
        data = read_input(source_file, nodes=nodes, shared=shared)
        plates = data.pop("plates", shared["plates"])
        data.pop("records", None)
        for section in ("environment", "numerics", "pathways"):
            if shared[section] is not None:
                data.setdefault(section, shared[section])
        validate_config(data, "experiment", "study", source=str(source_file))
        data.pop("schema_version")
        files = {path.name: fingerprint(path)}
        declared_hashes = data.pop("input_sha256", {})
        if not isinstance(declared_hashes, Mapping) or any(
            not isinstance(name, str) or not isinstance(checksum, str) for name, checksum in declared_hashes.items()
        ):
            raise ValueError("input_sha256 must map input paths to fingerprints")
        files.update(declared_hashes)
        def document(doc, parser, location):
            source = f"{source_file}#{location}"
            if isinstance(doc, str):
                if parser == Profile.read:
                    name, checksum, profile = Profile.read_reference(root, doc)
                    if files.setdefault(name, checksum) != checksum:
                        raise ValueError(f"Study input changed after loading: {name}")
                    return profile
                files[doc] = fingerprint(root / doc)
                doc = read_input(root / doc)
            if parser == Profile.read:
                return Profile.read(doc, source=source, nodes=nodes)
            if parser == WellProtocol.read:
                validate_config(doc, "experiment", "WellProtocol", source=source)
                return parser(doc, plates=plates)
            validate_config(doc, "experiment", "ObservationPlan", source=source)
            return parser(doc)

        for key, parser in (("protocol", WellProtocol.read), ("cell", Profile.read), ("compound", Profile.read),
                            ("condition", Profile.read), ("observation", ObservationPlan.read)):
            try:
                data[key] = document(data[key], parser, key)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{source_file} ({key}): {error}") from error
        extra = data.pop("additional_profiles", [])
        if not isinstance(extra, list):
            raise ValueError("additional_profiles must be a list of profile files or records")
        data["additional_profiles"] = tuple(
            document(doc, Profile.read, f"additional_profiles/{i}") for i, doc in enumerate(extra))
        return cls(**data, files=files, input_root=root)

    def __post_init__(self):
        _validate_seeds(self.seeds)
        if self.environment is not None:
            validate_config(self.environment, "experiment", "environment", source="environment")
        if self.numerics is not None:
            numerical_settings(self.numerics)
        validate_config(self.pathways, "experiment", "pathways", source="pathways")
        if self.pathways:
            declared = {cell["name"] for profile in (self.cell, self.compound, self.condition, *self.additional_profiles)
                        for cell in profile.settings.get("cell_definitions", ())}
            if unknown := self.pathways.keys() - declared:
                paths = ", ".join(f"pathways.{name}" for name in sorted(unknown))
                raise ValueError(f"{paths}: undeclared cell type")
        if set(self.observation.holdouts) - {w.name for w in self.protocol.wells}:
            raise ValueError("Unknown reserved well")
        if self.protocol.plate_washes and self.observation.carry_exchange_cells:
            raise ValueError("Washed cells cannot be carried from pre-exchange images")
        exchange_times = {event.time_min - self.protocol.treatment_min for event in self.protocol.exchanges}
        for time, side in self.observation.exchange_sides.items():
            if side == "post_exchange" and not any(math.isclose(float(time), event, rel_tol=0, abs_tol=1e-7)
                                                    for event in exchange_times):
                raise ValueError("A post_exchange sample must coincide with a declared bath replacement")
        if not self.inventories or len(set(self.inventories.values())) != len(self.inventories):
            raise ValueError("Assign one distinct material inventory to each monitored bath species")

    def _inputs(self):
        files = dict(self.files)
        for name, checksum in files.items():
            if fingerprint(self.input_root / name) != checksum:
                raise ValueError(f"Study input changed after loading: {name}")
        sources = (self.protocol.positions, *(record.positions for record in self.protocol.replicate_inputs.values()))
        positions_names = {source for source in sources if isinstance(source, str)}
        for source in sources:
            if isinstance(source, InlinePositions):
                with io.StringIO(source.csv_data) as stream:
                    self._validate_plate_rows(stream)
            elif isinstance(source, CellPlate) and len(source.cells) != self.protocol.plated_cells:
                raise ValueError(f"Plate for {self.protocol.name!r} has {len(source.cells)} cells, "
                                 f"but protocol.plated_cells is {self.protocol.plated_cells}")
        names = set(positions_names)
        scheduled_names = set()
        if self.protocol.founders is not None:
            if self.protocol.founders.table:
                names.add(self.protocol.founders.table)
            scheduled_names = set(self.protocol.founders.scheduled_outputs)
            names.update(scheduled_names)
        for name in names:
            if name is None:
                continue
            path = self.input_root / name
            files[name] = fingerprint(path)
            if name in positions_names:
                with path.open(newline="", encoding="utf-8-sig") as stream:
                    self._validate_plate_rows(stream)
        return files

    def _validate_plate_rows(self, stream):
        rows = csv.reader(stream)
        if next(rows, [])[:4] != ["x", "y", "z", "type"]:
            raise ValueError("Plating CSV must begin with x,y,z,type")
        if sum(bool(row) for row in rows) != self.protocol.plated_cells:
            raise ValueError("Plated count or positions rows do not match the protocol")

    def resolve(self):
        p, plan = self.protocol, self.observation
        files = self._inputs()
        setup = []
        for name, raw, lower in (("environment", self.environment, environment_settings),
                                 ("numerics", self.numerics, numerical_settings)):
            if raw is not None:
                setup.append(Profile(name=f"experiment-{name}", revision=p.revision, evidence=p.evidence,
                                     settings=lower(raw), parameters={}))
        pathways = (Profile(
            name=name, scope=cell_type, revision=self.cell.revision, evidence=self.cell.evidence, parameters={},
            settings={"cell_definitions": [{"name": cell_type,
                       "phenotype": {"intracellular_chemistry": chemistry}}]},
            origin=f"pathways.{cell_type}.{name}",
        ) for cell_type, group in self.pathways.items() for name, chemistry in group.items())
        profiles = resolve_profiles(*setup, self.cell, *pathways, self.compound, self.condition, *self.additional_profiles)
        combinations = ((profile, volume) for profile in profiles for volume in p.volumes_ml)
        for variant, ((settings, coverage), volume) in enumerate(combinations):
            overall = settings["overall"]
            if overall.get("time_units") != "min" or overall.get("space_units") not in ("micron", "um", "µm"):
                raise ValueError("Study clocks use minutes and distances use microns")
            dt = float(overall["dt_diffusion"])
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("Expected positive diffusion clock")
            duration = _steps(p.end_min, dt, "Horizon")
            sample = _steps(plan.interval_min, dt, "Image interval")
            _steps(p.treatment_min, plan.interval_min, "Treatment image")
            if rule := plan.withdrawal:
                if not {"G1", "S"} <= plan.phase_codes.keys() or rule.challenge_min > p.end_min:
                    raise ValueError("Withdrawal observations require G1, S and a challenge within the protocol")
                for at in (rule.challenge_min, rule.pulse_min, rule.followup_min):
                    if at:
                        _steps(at, plan.interval_min, "Withdrawal image")
            if not sample or duration % sample:
                raise ValueError("Image interval must divide the horizon")
            for event in p.liquid_events:
                if not p.track_medium:
                    _steps(event.time, plan.interval_min, "Liquid transfer image")
                    if event.withdrawal_mask is not None or event.duration_min > dt and sample > 1:
                        raise ValueError("Timed or local withdrawals between images require track_medium")
                _steps(event.time, dt, "Liquid transfer")
            for event in p.exchanges:
                _steps(event.time_min, plan.interval_min, "Exchange image")
            fields = {v["name"]: v for v in settings["microenvironment_setup"]["substrates"]}
            if p.initial_nM is not None:
                if p.initial_nM.keys() != fields.keys():
                    raise ValueError("A pre-dose formulation needs an initial concentration for every field")
                for name, value in p.initial_nM.items():
                    if fields[name].get("units") not in _NM:
                        raise ValueError(f"Unsupported initial field concentration units for {name}")
                    fields[name]["initial_condition"] = value / _NM[fields[name]["units"]]
            if not self.inventories.keys() <= fields.keys():
                raise ValueError("An inventory refers to a missing substrate")
            for k, v in fields.items():
                if v.get("units") not in _NM or any(_enabled(face.get("enabled", False)) for face in (
                    v.get("Dirichlet_boundary_condition", {}), *v.get("Dirichlet_options", ())
                )):
                    raise ValueError(f"Supply concentration units and a closed domain for {k}")
                if k in self.inventories and float(v.get("physical_parameter_set", {}).get("decay_rate", 0)):
                    raise ValueError("Resolve clearance as a measured sink for inventoried compounds")
            if p.cell_insertions is not None:
                if "cell_insertions" in settings:
                    raise ValueError("Use protocol.cell_insertions or a legacy model schedule as the sole insertion source")
                if p.cell_insertions:
                    settings["cell_insertions"] = [event.settings() for event in p.cell_insertions]
            for insertion in settings.get("cell_insertions", ()):
                if name := insertion.get("positions"):
                    files[name] = fingerprint(self.input_root / name)
            if p.founders is not None:
                founders = self._validate_founder_fields(settings, p.founders)
            side = math.sqrt(p.area_um2)
            depth = volume * 1e12 / p.area_um2
            x0 = y0 = 0
            extent_x = extent_y = side
            if p.geometry and p.geometry.shape == "disk":
                x, y = p.geometry.center_um
                x0, y0 = x - p.geometry.radius_um, y - p.geometry.radius_um
                extent_x = extent_y = 2 * p.geometry.radius_um
            elif p.geometry:
                pitch = math.sqrt(p.area_um2 / sum(v > 0 for v in p.geometry.depths_um))
                extent_x, extent_y = (pitch * n for n in p.mesh_xy)
            domain = Domain(x_min=x0, x_max=x0 + extent_x, y_min=y0, y_max=y0 + extent_y,
                            z_min=-depth/2, z_max=depth/2, dx=extent_x/p.mesh_xy[0], dy=extent_y/p.mesh_xy[1],
                            dz=depth, use_2d=True)
            replicate_inputs = {}
            generated = {}
            founder_receipts = {}
            replicate_names = {well.replicate for well in p.wells}
            for replicate in sorted(replicate_names):
                override = p.replicate_inputs.get(replicate)
                positions = override.positions if override and override.positions is not None else p.positions
                if isinstance(positions, AsynchronousPlate):
                    if id(positions) not in generated:
                        generated[id(positions)] = positions.materialize(p, settings)
                    positions = generated[id(positions)]
                seeds = override.seeds if override and override.seeds is not None else self.seeds
                if isinstance(positions, CellPlate):
                    plating_sha256 = digest(canonical(asdict(positions)).encode())
                elif isinstance(positions, InlinePositions):
                    plating_sha256 = digest(positions.csv_data.encode())
                else:
                    plating_sha256 = files.get(positions)
                founder_receipt = None
                if p.founders is not None and positions is not None:
                    output = p.founders.output
                    founder_seed = p.founders.seed
                    if len(replicate_names) > 1:
                        path = Path(output)
                        suffix = hashlib.sha256(replicate.encode("utf-8")).hexdigest()[:10]
                        output = str(path.with_name(f"{path.stem}.rep-{suffix}{path.suffix}"))
                        founder_seed = _derived_seed(founder_seed, f"replicate:{replicate}")
                    founder_receipt = materialize_founder_csv(
                        founders, positions, output, root=self.input_root, seed=founder_seed)
                    positions = founder_receipt.path
                    plating_sha256 = founder_receipt.output_sha256
                    files[positions] = founder_receipt.output_sha256
                elif p.founders is not None and not p.founders.scheduled_outputs:
                    raise ValueError("Founder plate sampling needs real initial positions")
                founder_receipts[replicate] = [founder_receipt] if founder_receipt is not None else []
                replicate_inputs[replicate] = (positions, tuple(seeds), p.plated_cells, plating_sha256)
            if len(settings["cell_definitions"]) != 1 and p.plated_cells and any(
                not data[0] for data in replicate_inputs.values()
            ):
                raise ValueError("Specify positions for every mixed-type replicate")
            scheduled_by_replicate = {}
            scheduled_paths_by_replicate = {}
            if p.founders is not None and p.founders.scheduled_outputs:
                source_to_output = {str((self.input_root / source).resolve()): output
                                    for source, output in p.founders.scheduled_outputs.items()}
                observed_sources = set()
                for insertion in settings.get("cell_insertions", ()):
                    source_path = insertion.get("positions")
                    if source_path is None:
                        continue
                    source_identity = str((self.input_root / source_path).resolve())
                    if source_identity not in source_to_output:
                        continue
                    observed_sources.add(source_identity)
                    base_output = source_to_output[source_identity]
                    for replicate in sorted(replicate_names):
                        replicate_paths = scheduled_paths_by_replicate.setdefault(replicate, {})
                        if source_identity in replicate_paths:
                            continue
                        output = base_output
                        if len(replicate_names) > 1:
                            path = Path(output)
                            suffix = hashlib.sha256(replicate.encode("utf-8")).hexdigest()[:10]
                            output = str(path.with_name(f"{path.stem}.rep-{suffix}{path.suffix}"))
                        insertion_seed = _derived_seed(p.founders.seed,
                            f"scheduled:{replicate}:{insertion['time']}:{source_path}")
                        receipts = scheduled_by_replicate.setdefault(replicate, [])
                        if any(receipt.path == str((self.input_root / output).resolve()) for receipt in receipts):
                            continue
                        receipt = materialize_founder_csv(
                            founders, source_path, output, root=self.input_root, seed=insertion_seed)
                        files[receipt.path] = receipt.output_sha256
                        founder_receipts[replicate].append(receipt)
                        receipts.append(receipt)
                        replicate_paths[source_identity] = receipt.path
                unmatched = set(source_to_output) - observed_sources
                if unmatched:
                    raise ValueError(f"Scheduled founder sources do not match cell_insertions: {sorted(unmatched)}")
            for well in p.wells:
                positions, seeds, plated_cells, plating_sha256 = replicate_inputs[well.replicate]
                initial = InitialConditions(positions=positions) if positions else InitialConditions(cells_per_type=plated_cells)
                for seed in seeds:
                    model = Model(settings=settings, domain=domain, initial_conditions=initial,
                                  input_root=self.input_root,
                                  track_lineage=True, seed=seed, plate_washes=p.plate_washes or None,
                                  plate_surface=p.plate_surface)
                    for insertion in model.settings.get("cell_insertions", ()):
                        if "positions" not in insertion:
                            continue
                        source_identity = str((self.input_root / insertion["positions"]).resolve())
                        replacement_path = scheduled_paths_by_replicate.get(well.replicate, {}).get(source_identity)
                        if replacement_path is not None:
                            insertion["positions"] = replacement_path
                    model.duration = (duration - 0.5) * dt
                    model.settings["save"] = {"full_data": {"enable": True, "interval": plan.interval_min}}
                    if plan.flux_output == "well":
                        model.settings["save"]["full_data"]["flux_columns"] = plan.requested_flux_columns()
                    if not well.doses_nM.keys() <= fields.keys():
                        raise ValueError("A well dose names an unknown substrate")
                    if p.track_medium:
                        model.settings["track_medium"] = True
                    schedule = model.settings["medium_schedule"] = []
                    for exchange in p.exchanges:
                        if exchange.action == "return":
                            schedule.extend({"time": exchange.time_min, "action": "return", "substrate": name,
                                             "fraction": exchange.fraction} for name in fields)
                            continue
                        if exchange.fresh_nM.keys() != fields.keys():
                            raise ValueError("Each physical exchange needs a fresh concentration for every field")
                        for name, value in exchange.fresh_nM.items():
                            dose = well.doses_nM[name] if value == "dose" else value
                            schedule.append({"time": exchange.time_min, "substrate": name, "fraction": exchange.fraction,
                                             "concentration": dose / _NM[fields[name]["units"]]})
                    physical = (p.liquid_events or p.surface_gases or p.liquid_layers > 1 or p.circulation or p.geometry
                                or p.extracellular_chemistry)
                    if physical:
                        if p.gas_transfer and any(not math.isclose(x.interval_min, dt) for x in p.gas_transfer):
                            raise ValueError("Dynamic gas boundaries run each diffusion step. Use surface_gases or match interval_min")
                        gases = p.surface_gases or tuple(SurfaceGas(substrate=g.substrate,
                            equilibrium_mM=g.equilibrium_nM / 1e6, velocity_um_per_min=g.velocity_um_per_min)
                            for g in p.gas_transfer)
                        fluid = WellFluid.compose(volume, p.liquid_events, p.exchanges, well.doses_nM,
                                                  layers=p.liquid_layers, surface_gases=gases)
                        del model.settings["medium_schedule"]
                        model.settings["well_fluid"] = replace(
                            fluid, geometry=p.geometry, circulation=p.circulation,
                            chemistry=p.extracellular_chemistry)._settings()
                        model.validate()
                    if p.gas_transfer and not physical:
                        changes = {(_steps(x["time"], dt, "Exchange"), x["substrate"]): x for x in schedule}
                        for gas in p.gas_transfer:
                            name = gas.substrate
                            stride = _steps(gas.interval_min, dt, "Gas interval")
                            if (name not in fields or name in well.doses_nM or not stride or stride % sample
                                    or duration % stride or any(_steps(e.time_min, dt, "Exchange") % stride
                                                               for e in p.exchanges)):
                                raise ValueError("Gas transfer needs a non-dose field and aligned image and exchange times")
                            fraction = gas.fraction(depth)
                            if not fraction:
                                continue
                            target = gas.equilibrium_nM / _NM[fields[name]["units"]]
                            for step in range(0, duration, stride):
                                change = changes.setdefault((step, name), dict(
                                    time=step * dt, substrate=name, fraction=0, concentration=0))
                                # Compose replacement followed by exact gas-only relaxation in one native update.
                                retained = (1 - fraction) * change["fraction"]
                                change["concentration"] = ((retained * change["concentration"] + fraction * target)
                                                           / (retained + fraction))
                                change["fraction"] = retained + fraction
                        schedule[:] = sorted(changes.values(), key=lambda change: change["time"])
                    from .well_material import inventory_weights
                    inventory_weights(model, self.inventories)
                    evidence = dict(coverage)
                    if any(x.evidence.status not in {"measured", "derived"} for x in (p, plan)):
                        evidence["status"] = "open"
                    source = "inline" if isinstance(positions, (InlinePositions, CellPlate)) else positions
                    yield ResolvedWell(model, well, volume, variant, seed, source, plated_cells, plating_sha256,
                                       evidence, dict(files), tuple(founder_receipts[well.replicate]))

    def run(self, output, *, executable, backend, revision, capacity, diagnostic=False, checkpoint_interval=None,
            temporary_snapshots=None):
        """Validate all native inputs before advancing a well. Diagnostic runs retain every open assumption."""
        prepared = self.prepare(output, executable=executable, backend=backend, revision=revision,
                                capacity=capacity, diagnostic=diagnostic, checkpoint_interval=checkpoint_interval,
                                temporary_snapshots=temporary_snapshots)
        return prepared.execute()

    def prepare(self, output, *, executable, backend, revision, capacity, diagnostic=False, checkpoint_interval=None,
                temporary_snapshots=None):
        """Freeze and validate all variants without launching a simulation."""
        return prepare_study(self, output, executable=executable, backend=backend, revision=revision,
                             capacity=capacity, diagnostic=diagnostic, checkpoint_interval=checkpoint_interval,
                             temporary_snapshots=temporary_snapshots)

    @staticmethod
    def _validate_founder_fields(settings, plan):
        definitions = {cell["name"]: cell for cell in settings.get("cell_definitions", ())}
        if plan.cell_type not in definitions:
            raise ValueError(f"Founder cell type {plan.cell_type!r} is not declared by the resolved cell profile")
        definition = definitions[plan.cell_type]
        phenotype = definition.get("phenotype", {})
        chemistry = phenotype.get("intracellular_chemistry", {})
        species = {row.get("name") for row in chemistry.get("species", ())}
        counted = {row["name"] for row in phenotype.get("protein_synthesis", {}).get("proteins", ())
                   if row.get("counting") is not None}
        for name in plan.fields:
            if name.removeprefix("pool_fmol.") in counted:
                raise ValueError(f"Founder field {name!r} conflicts with counting.initial_molecules")
            if name.startswith("pool_fmol.") and name.removeprefix("pool_fmol.") not in species:
                raise ValueError(f"Founder field {name!r} is not a configured chemical pool")
            if name in {"replication_fraction", "dna_nucleotide_fmol", "dna_analog_fmol"} and not chemistry.get("replication"):
                raise ValueError(f"Founder field {name!r} requires configured replication")
            if name.startswith("dna_lesions.") and name.split(".", 1)[1] not in {
                    d["lesion_class"] for d in chemistry.get("lesion_classes", ())}:
                raise ValueError(f"Unknown named lesion field {name}")
            if name == "dna_lesions" and not chemistry.get("dna_damage"):
                raise ValueError("Founder field 'dna_lesions' requires configured DNA damage")
        distributions = definition.get("initial_parameter_distributions", {})
        if _enabled(distributions.get("enabled", True)):
            collisions = {row.get("behavior") for row in distributions.get("distributions", ())
                          if _enabled(row.get("enabled", True))} & set(plan.fields)
            if collisions:
                raise ValueError(f"Founder fields collide with initial parameter distributions: {sorted(collisions)}")
        if {"chromosome_units", "unattached_units", "merotelic_units"}.intersection(plan.fields):
            if not (mitosis := chemistry.get("mitosis")):
                raise ValueError("Spindle and chromosome founder inputs require mitosis")
            reference = int(mitosis["reference_units"])
            if plan.chromosome_reference_units not in (None, reference):
                raise ValueError("Founder reference count conflicts with the resolved cell type")
            plan = replace(plan, chromosome_reference_units=reference)
        if "replication_fraction" in plan.fields:
            from .chemistry import Replication
            rep = Replication._read(chemistry["replication"])
            target = rep.forks.target_fmol if rep.forks else rep.target_fmol
            if plan.replication_target_fmol is not None and not math.isclose(target, plan.replication_target_fmol):
                raise ValueError("Founder replication target conflicts with the resolved cell type")
            linked = set(plan.linked_fields)
            if rep.forks and (gate := rep.forks.origin_licensing):
                linked.update(("pool_fmol." + gate.free_helicase, "pool_fmol." + gate.loaded_helicase))
            plan = replace(plan, replication_target_fmol=target, linked_fields=tuple(sorted(linked)))
        return plan


if __name__ == "__main__":
    import sys

    from .cli import main

    main(["run", *sys.argv[1:]])
