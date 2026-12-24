"""Founder plate sampling and native initial-cell CSV materialization."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import random
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from .config import InlinePositions
from .plating import CellPlate
from .study_profiles import fingerprint

_KNOWN_UNITS = {
    "volume": {"um3", "um^3", "µm3", "µm^3", "μm3", "μm^3", "µm³", "μm³"},
    "phase_index": {"1", "dimensionless"},
    "phase_elapsed": {"min"},
    "replication_fraction": {"1", "dimensionless"},
    "dna_lesions": {"count"},
    "chromosome_units": {"groups"},
    "unattached_units": {"groups"},
    "merotelic_units": {"groups"},
    "dna_nucleotide_fmol": {"fmol"},
    "dna_analog_fmol": {"fmol"},
}
_INITIAL_FIELDS = {"volume", "phase_index", "phase_elapsed", "replication_fraction", "dna_lesions",
                   "dna_nucleotide_fmol", "dna_analog_fmol", "chromosome_units", "unattached_units", "merotelic_units"}


@dataclass(frozen=True, kw_only=True)
class FounderField:
    """A CSV column and provenance. Lognormal `cv` is conditional on nonzero draws.

    `mean` is the arithmetic plate mean. The materializer preserves that finite-plate
    mean exactly, including when the explicit zero fraction is nonzero.
    """

    unit: str
    evidence: str
    mean: float | None = None
    cv: float | None = None
    zero_fraction: float | None = None
    compartment_volume_um3_column: str | None = None

    def __post_init__(self):
        if not isinstance(self.unit, str) or not self.unit.strip() or not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("Founder fields require a unit and provenance statement")
        if self.mean is not None and (isinstance(self.mean, bool) or not math.isfinite(self.mean) or self.mean < 0):
            raise ValueError("Founder arithmetic means must be finite and nonnegative")
        if self.cv is not None and (isinstance(self.cv, bool) or not math.isfinite(self.cv) or self.cv < 0):
            raise ValueError("Founder coefficients of variation must be finite and nonnegative")
        if self.zero_fraction is not None and (
            isinstance(self.zero_fraction, bool) or not math.isfinite(self.zero_fraction)
            or not 0 <= self.zero_fraction < 1
        ):
            raise ValueError("Founder zero fractions must be in [0, 1)")


@dataclass(frozen=True, kw_only=True)
class FounderPlan:
    """One independently seeded founder plate specification."""

    source: str
    mode: str
    output: str
    seed: int
    cell_type: str
    fields: Mapping[str, FounderField]
    table: str | None = None
    table_csv: str | None = None
    condition: str | None = None
    strata: tuple[str, ...] = ()
    scheduled_outputs: Mapping[str, str] = field(default_factory=dict)
    shuffle_groups: tuple[tuple[str, ...], ...] = ()
    replication_target_fmol: float | None = None
    chromosome_reference_units: int | None = None
    linked_fields: tuple[str, ...] = ()

    def permutation_groups(self):
        # A group's columns always travel with one donor. Proteins can be
        # explicitly grouped with licensing or other source measurements.
        linked = set(self.fields) & ((_INITIAL_FIELDS - {"dna_lesions"}) | set(self.linked_fields))
        for name, spec in self.fields.items():
            if spec.compartment_volume_um3_column in self.fields:
                linked.update((name, spec.compartment_volume_um3_column))
        groups = [set(g) for g in self.shuffle_groups]
        assigned = [k for g in self.shuffle_groups for k in g]
        if (len(assigned) != len(set(assigned)) or set(assigned) - self.fields.keys()
                or any(not g for g in groups)):
            raise ValueError("Founder shuffle groups must be nonempty, disjoint and defined")
        if linked:
            if linked.intersection(assigned):
                if not any(linked <= group for group in groups):
                    raise ValueError("Cannot separate linked founder measurements")
            else:
                groups.append(linked)
        groups.extend({k} for k in self.fields if k not in linked and k not in assigned)
        return [tuple(sorted(g)) for g in groups]

    def __post_init__(self):
        if self.chromosome_reference_units is not None and (
                type(self.chromosome_reference_units) is not int or not 1 <= self.chromosome_reference_units <= 2**23):
            raise ValueError("Expected a positive integer chromosome_reference_units")
        if ("unattached_units" in self.fields) != ("merotelic_units" in self.fields):
            raise ValueError("Measure both spindle counts in a founder")
        if self.replication_target_fmol is not None and (
                isinstance(self.replication_target_fmol, bool) or not math.isfinite(self.replication_target_fmol)
                or self.replication_target_fmol <= 0):
            raise ValueError("Expected positive replication_target_fmol")
        if self.shuffle_groups and self.mode != "within_stratum_shuffle":
            raise ValueError("Shuffle groups require within_stratum_shuffle")
        modes = {"synthetic": {"lognormal", "constant_mean"},
                 "empirical": {"whole_rows", "within_stratum_shuffle", "constant_mean"}}
        if self.source not in modes or self.mode not in modes[self.source]:
            raise ValueError("Use a supported synthetic or empirical founder sampling mode")
        if not isinstance(self.output, str) or not self.output.strip() or not isinstance(self.cell_type, str) or not self.cell_type.strip():
            raise ValueError("Founder output and cell type are required")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Founder plate seed must be an unsigned 64-bit integer")
        if not self.fields or any(not isinstance(name, str) or not name.strip()
                                  or not isinstance(value, FounderField)
                                  for name, value in self.fields.items()):
            raise ValueError("Declare named founder fields")
        if set(self.fields) & {"x", "y", "z", "type"}:
            raise ValueError("Founder fields cannot replace native position or cell-type columns")
        if set(self.fields) & set(self.strata):
            raise ValueError("Stratum labels cannot also be sampled founder fields")
        if len(set(self.strata)) != len(self.strata) or any(not x for x in self.strata):
            raise ValueError("Founder strata must be distinct nonempty column names")
        for name, value in self.fields.items():
            if name not in _INITIAL_FIELDS and not name.startswith(("pool_fmol.", "dna_lesions.")):
                raise ValueError(f"Unsupported native founder field {name!r}")
            if name.startswith("pool_fmol.") and not name.removeprefix("pool_fmol."):
                raise ValueError("A chemical pool founder field needs a species name")
            expected = {"count"} if name.startswith("dna_lesions.") else _KNOWN_UNITS.get(name)
            if name.startswith("pool_fmol.") or name.endswith("_fmol"):
                expected = {"fmol"}
            if value.compartment_volume_um3_column is not None or value.unit == "mM":
                if (self.source != "empirical" or self.mode == "constant_mean" or not name.startswith("pool_fmol.")
                        or value.unit != "mM" or not isinstance(value.compartment_volume_um3_column, str)
                        or not value.compartment_volume_um3_column.strip()):
                    raise ValueError("Empirical concentrations require a measured compartment volume column in µm³")
                continue
            if expected is not None and value.unit not in expected:
                raise ValueError(f"Founder field {name!r} requires units {sorted(expected)}")
        if self.source == "synthetic":
            if self.table is not None or self.table_csv is not None or self.condition is not None or self.strata:
                raise ValueError("Synthetic founder inputs do not use empirical table metadata")
            for name, value in self.fields.items():
                if value.mean is None:
                    raise ValueError(f"Synthetic founder field {name!r} needs an explicit arithmetic mean")
                if self.mode == "lognormal" and (value.cv is None or value.zero_fraction is None):
                    raise ValueError(f"Lognormal founder field {name!r} needs explicit cv and zero_fraction")
                if self.mode == "lognormal" and name in {"phase_index", "dna_lesions", "replication_fraction", "chromosome_units", "unattached_units", "merotelic_units"}:
                    raise ValueError(f"Lognormal sampling is unsupported for discrete or bounded field {name!r}")
                if self.mode == "constant_mean" and (value.cv is not None or value.zero_fraction is not None):
                    raise ValueError("A constant mean plate takes only explicit means, not spread parameters")
        else:
            if (self.table is None) == (self.table_csv is None):
                raise ValueError("Supply exactly one empirical founder table path or table_csv")
            table = self.table if self.table is not None else self.table_csv
            if (not isinstance(table, str) or not table.strip()
                    or not isinstance(self.condition, str) or not self.condition.strip()):
                raise ValueError("Empirical founder inputs require a table and source condition")
            if any(value.cv is not None or value.zero_fraction is not None for value in self.fields.values()):
                raise ValueError("Empirical founder fields do not take synthetic distribution parameters")
            if self.mode == "constant_mean" and any(value.mean is None for value in self.fields.values()):
                raise ValueError("An empirical constant mean plate needs an explicit mean for every field")
        if any(not isinstance(source, str) or not source.strip() or not isinstance(output, str) or not output.strip()
               for source, output in self.scheduled_outputs.items()):
            raise ValueError("Scheduled founder mappings must name source and output CSV paths")
        if self.mode == "within_stratum_shuffle":
            self.permutation_groups()
        outputs = [self.output, *self.scheduled_outputs.values()]
        if len(set(outputs)) != len(outputs):
            raise ValueError("Founder materialization outputs must be unique")

    @classmethod
    def read(cls, data):
        if not isinstance(data, Mapping):
            raise ValueError("Founder plan must be a mapping")
        return cls(**{**data,
                      "fields": {name: value if isinstance(value, FounderField) else FounderField(**value)
                                 for name, value in data["fields"].items()},
                      "strata": tuple(data.get("strata", ())),
                      "shuffle_groups": tuple(tuple(g) for g in data.get("shuffle_groups", ())),
                      "linked_fields": tuple(data.get("linked_fields", ())),
                      "scheduled_outputs": dict(data.get("scheduled_outputs", {}))})


@dataclass(frozen=True, kw_only=True)
class FounderMaterialization:
    path: str
    seed: int
    source_rows: tuple[int | None, ...]
    field_source_rows: Mapping[str, tuple[int | None, ...]]
    input_sha256: Mapping[str, str]
    output_sha256: str
    totals: Mapping[str, float]


def _derived_seed(seed: int, key: str) -> int:
    payload = f"physicell-founder-v1\0{seed}\0{key}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _read_csv(source: Path | str, label: str):
    stream = (source.open(newline="", encoding="utf-8-sig") if isinstance(source, Path)
              else io.StringIO(source))
    with stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{label} CSV needs unique column names")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{label} CSV rows cannot have extra values beyond the header")
    return list(reader.fieldnames), rows


def _number(text: str, field_name: str, row_number: int) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Founder field {field_name!r} is not numeric at row {row_number}") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Founder field {field_name!r} must be finite and nonnegative at row {row_number}")
    return value


def _coordinate(text: str, axis: str, row_number: int) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Position {axis!r} is not numeric at row {row_number}") from error
    if not math.isfinite(value):
        raise ValueError(f"Position {axis!r} must be finite at row {row_number}")
    return value


def _sample_indices(plan: FounderPlan, n: int, table_rows: int):
    rng = random.Random(_derived_seed(plan.seed, "empirical-row-selection"))
    return [rng.randrange(table_rows) for _ in range(n)]


def _lognormal_draws(seed, fields, n):
    output = {}
    for name, field_spec in fields.items():
        rng = random.Random(_derived_seed(seed, f"lognormal:{name}"))
        zero_fraction = field_spec.zero_fraction
        sigma2 = math.log1p(field_spec.cv * field_spec.cv)
        sigma = math.sqrt(sigma2)
        if n == 0 or field_spec.mean == 0:
            output[name] = ["0"] * n
            continue
        positive_mean = field_spec.mean / (1 - zero_fraction)
        target = n * field_spec.mean
        if not math.isfinite(positive_mean) or not math.isfinite(sigma) or not math.isfinite(target):
            raise ValueError(f"Founder distribution for {name!r} exceeds finite numeric range")
        mu = math.log(positive_mean) - sigma2 / 2
        positive = [i for i in range(n) if rng.random() >= zero_fraction]
        if not positive:
            raise ValueError(f"All draws for {name!r} were zero despite a positive target inventory")
        log_raw = {i: rng.normalvariate(mu, sigma) for i in positive}
        shift = max(log_raw.values())
        raw_positive = {i: math.exp(value - shift) for i, value in log_raw.items()}
        positive_total = math.fsum(raw_positive.values())
        scale = target / positive_total
        raw = [raw_positive[i] * scale if i in raw_positive else 0.0 for i in range(n)]
        last = positive[-1]
        raw[last] = target - math.fsum(raw[i] for i in positive[:-1])
        output[name] = [format(value, ".17g") for value in raw]
    return output


@dataclass(frozen=True, kw_only=True)
class AsynchronousPlate:
    """Stable age distribution for a four-phase, origin-licensed doubling population."""

    cell_type: str
    seed: int
    g1_min: float
    s_min: float
    reserve_min: float
    edge_margin_um: float
    mesh_multipliers: tuple[int, ...]
    lognormal_pools: Mapping[str, FounderField] = field(default_factory=dict)
    distribution: str = "asynchronous"

    def __post_init__(self):
        if self.distribution != "asynchronous" or type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Asynchronous plating requires an unsigned 64-bit seed")
        for name in ("g1_min", "s_min", "reserve_min", "edge_margin_um"):
            x = getattr(self, name)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"Invalid asynchronous plating {name}")
        if not self.g1_min or not self.s_min:
            raise ValueError("Plating phase durations must be positive")
        if 1 not in self.mesh_multipliers or any(type(m) is not int or m < 1 for m in self.mesh_multipliers):
            raise ValueError("Plating mesh multipliers must be positive integers including 1")
        for name, spec in self.lognormal_pools.items():
            if spec.unit != "fmol" or None in (spec.mean, spec.cv, spec.zero_fraction):
                raise ValueError(f"Plating pool {name} needs a mean in fmol, cv and zero_fraction")

    @classmethod
    def read(cls, data):
        return cls(**{**data, "mesh_multipliers": tuple(data["mesh_multipliers"]),
                      "lognormal_pools": {k: FounderField(**v) for k, v in data.get("lognormal_pools", {}).items()}})

    def _positions(self, protocol):
        disk = protocol.geometry
        if disk and disk.shape != "disk":
            raise ValueError("Asynchronous plating supports square or disk geometries")
        side = 2 * disk.radius_um if disk else math.sqrt(protocol.area_um2)
        margin = self.edge_margin_um
        if 2 * margin >= side:
            raise ValueError("Plating edge margin leaves no space")
        meshes = [(m * protocol.mesh_xy[0], m * protocol.mesh_xy[1]) for m in self.mesh_multipliers]
        rng = random.Random(f"{self.seed}/plate")
        for _ in range(protocol.plated_cells):
            for attempt in range(10000):
                x, y = (rng.uniform(margin, side - margin) for _ in range(2))
                if not disk:
                    yield x, y
                    break
                r = disk.radius_um
                if math.hypot(x - r, y - r) > r - margin:
                    continue
                # A retained cell must be over a wet column on every requested grid.
                if all(math.hypot((int(x / side * nx) + 0.5) / nx - 0.5,
                                  (int(y / side * ny) + 0.5) / ny - 0.5) <= 0.5 for nx, ny in meshes):
                    yield x + (disk.center_um[0] - r), y + (disk.center_um[1] - r)
                    break
            else:
                raise ValueError("No suitable wet columns for the requested plate and margin")

    def materialize(self, protocol, settings):
        try:
            types = {cell["name"]: cell["phenotype"] for cell in settings["cell_definitions"]}
            phenotype = types[self.cell_type]
            chemistry = phenotype["intracellular_chemistry"]
            replication = chemistry["replication"]
            forks = replication["forks"]
            licensing = forks["origin_licensing"]
            free, loaded = licensing["free_helicase"], licensing["loaded_helicase"]
            pools = {p["name"]: p.get("initial_fmol", 0) for p in chemistry["species"]}
            supply = pools[free] + pools[loaded]
            clocks = {item["index"]: item["value"] for item in phenotype["cycle"]["phase_durations"]}
            durations = self.g1_min, self.s_min, clocks[2], clocks[3]
        except KeyError as error:
            raise ValueError(f"Asynchronous plate for {self.cell_type} lacks {error}") from error
        if (phenotype["cycle"]["code"] != 6 or replication["phase"] != 1 or replication["exit_phase"] != 2
                or any(t <= 0 or not math.isfinite(t) for t in durations)):
            raise ValueError("Asynchronous plating requires G1, S, G2 and M phases with positive durations")
        bases = {replication["nucleotide"]: forks["nucleotides_per_bp"],
                 **forks.get("additional_nucleotides_per_bp", {})}
        for name in self.lognormal_pools:
            if name not in pools or name in (free, loaded) or name in bases:
                raise ValueError(f"Plating pool {name} must be declared and independent of phase initialization")
        fields = {"pool_fmol." + k: v for k, v in self.lognormal_pools.items()}
        draws = _lognormal_draws(self.seed, fields, protocol.plated_cells)
        genome = forks["template_bp"]
        reserve_bp = 2 * forks["initial_fired_origins"] * forks["speed_bp_per_min"] * self.reserve_min
        ages = random.Random(f"{self.seed}/age")
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "z", "type", f"pool_fmol.{free}", f"pool_fmol.{loaded}",
                         "phase_index", "phase_elapsed", "replication_fraction", "dna_nucleotide_fmol",
                         *("pool_fmol." + name for name in bases), *draws))
        for index, (x, y) in enumerate(self._positions(protocol)):
            age = -sum(durations) * math.log2(1 - ages.random() / 2)
            bound = pools[loaded] * min(1, age / self.g1_min)
            for phase, duration in enumerate(durations):
                if age < duration:
                    break
                age -= duration
            copied = (age / self.s_min if phase == 1 else int(phase > 1)) * genome
            reserve = min(reserve_bp, genome - copied) if phase == 1 else 0
            writer.writerow((x, y, 0, self.cell_type, supply - bound, bound, phase, age,
                             copied / genome if phase == 1 else 0,
                             copied * forks["nucleotides_per_bp"] / 602214076,
                             *(pools[k] + reserve * v / 602214076 for k, v in bases.items()),
                             *(values[index] for values in draws.values())))
        return InlinePositions(stream.getvalue())


def _draw(plan: FounderPlan, n: int, table_rows):
    """Return values and per-field source-row traces for one plate."""
    if plan.mode == "constant_mean":
        values = {name: [format(value.mean, ".17g")] * n for name, value in plan.fields.items()}
        sources = {name: (None,) * n for name in plan.fields}
        return values, (None,) * n, sources
    if plan.source == "synthetic":
        output = _lognormal_draws(plan.seed, plan.fields, n)
        sources = {name: (None,) * n for name in plan.fields}
        return output, (None,) * n, sources

    indices = _sample_indices(plan, n, len(table_rows))
    output = {name: [table_rows[i][name] for i in indices] for name in plan.fields}
    field_sources = {name: [i + 2 for i in indices] for name in plan.fields}
    if plan.mode == "within_stratum_shuffle":
        groups = defaultdict(list)
        for plate_index, table_index in enumerate(indices):
            key = tuple(table_rows[table_index][column] for column in plan.strata)
            groups[key].append(plate_index)
        for group in plan.permutation_groups():
            rng = random.Random(_derived_seed(plan.seed, "stratum-shuffle:" + "|".join(group)))
            for positions in groups.values():
                donors = positions.copy()
                rng.shuffle(donors)
                for name in group:
                    for index, donor in zip(positions, donors, strict=True):
                        output[name][index] = table_rows[indices[donor]][name]
                        field_sources[name][index] = indices[donor] + 2
    return output, tuple(i + 2 for i in indices), {name: tuple(rows) for name, rows in field_sources.items()}


def materialize_founder_csv(
    plan: FounderPlan,
    positions_path: str | Path | InlinePositions | CellPlate,
    output_path: str | Path,
    *,
    root: str | Path,
    seed: int | None = None,
) -> FounderMaterialization:
    """Overlay sampled founder state on real native positions and return replay provenance."""
    root = Path(root).resolve()
    if isinstance(positions_path, CellPlate):
        positions_path = InlinePositions(positions_path.csv_text())
    if isinstance(positions_path, InlinePositions):
        positions = positions_path
        inputs = {"inline": hashlib.sha256(positions.csv_data.encode("utf-8")).hexdigest()}
    else:
        positions = (root / positions_path).resolve(strict=True)
        inputs = {str(positions): fingerprint(positions)}
    output = Path(output_path)
    output = output if output.is_absolute() else root / output
    table_path = None
    if plan.table:
        table_path = Path(plan.table)
        table_path = table_path if table_path.is_absolute() else root / table_path
    if table_path is not None:
        table_path = table_path.resolve(strict=True)
    output = output.resolve()
    if output in {positions, table_path}:
        raise ValueError("Founder output must not overwrite positions or the empirical source table")
    columns, position_rows = _read_csv(
        positions.csv_data if isinstance(positions, InlinePositions) else positions, "Native positions")
    if columns[:4] != ["x", "y", "z", "type"] or not position_rows:
        raise ValueError("Founder positions CSV must begin x,y,z,type and contain at least one cell")
    if any(row.get("type") != plan.cell_type for row in position_rows):
        raise ValueError(f"Founder positions must all use configured cell type {plan.cell_type!r}")
    for index, row in enumerate(position_rows, start=2):
        for axis in ("x", "y", "z"):
            _coordinate(row.get(axis), axis, index)
    n = len(position_rows)
    extra_columns = [name for name in plan.fields if name in columns]
    if any((row.get(name) or "").strip() for name in extra_columns for row in position_rows):
        raise ValueError("Founder fields collide with nonempty values already present in the positions CSV")

    if plan.mode == "within_stratum_shuffle" and len(plan.permutation_groups()) < 2:
        raise ValueError("Founder shuffle requires an independent contrast group")
    table_rows = []
    table = table_path if table_path is not None else plan.table_csv
    if table is not None:
        table_columns, table_rows = _read_csv(table, "Empirical founder")
        required = set(plan.fields) | set(plan.strata)
        if not required <= set(table_columns):
            raise ValueError(f"Empirical founder table is missing columns: {sorted(required - set(table_columns))}")
        if not table_rows:
            raise ValueError("Empirical founder table must contain at least one row")
        if "cell_type" in table_columns and any(row["cell_type"] != plan.cell_type for row in table_rows):
            raise ValueError("Empirical founder table contains a different cell type")
        if "condition" in table_columns and any(row["condition"] != plan.condition for row in table_rows):
            raise ValueError("Empirical founder table contains a different source condition")
        for index, row in enumerate(table_rows, start=2):
            measured = dict(row)
            if "replication_fraction" in plan.fields:
                fraction = _number(row["replication_fraction"], "replication_fraction", index)
                if fraction > 1:
                    raise ValueError("Founder replication fractions must not exceed one")
                if fraction and plan.replication_target_fmol is not None:
                    bound = sum(_number(row.get(k, "0"), k, index)
                                for k in ("dna_nucleotide_fmol", "dna_analog_fmol") if k in plan.fields)
                    target = plan.replication_target_fmol
                    if "chromosome_units" in plan.fields:
                        if not plan.chromosome_reference_units:
                            raise ValueError("Specify chromosome_reference_units when scaling template size")
                        target *= _number(row["chromosome_units"], "chromosome_units", index) / plan.chromosome_reference_units
                    if fraction * target > bound * (1 + 4 * 2**-23):
                        raise ValueError(f"Insufficient DNA-bound inventory at source row {index}")
            for name, spec in plan.fields.items():
                value = _number(measured[name], name, index)
                if volume_column := spec.compartment_volume_um3_column:
                    volume = _number(measured.get(volume_column), volume_column, index)
                    if volume <= 0:
                        raise ValueError(f"Expected a positive compartment volume at source row {index}")
                    row[name] = format(value * volume * 1e-3, ".17g")
        if table_path is not None:
            inputs[str(table_path)] = fingerprint(table_path)
        else:
            inputs["table_csv"] = hashlib.sha256(plan.table_csv.encode("utf-8")).hexdigest()

    actual_seed = plan.seed if seed is None else seed
    if type(actual_seed) is not int or not 0 <= actual_seed < 2**64:
        raise ValueError("Founder materialization seed must be an unsigned 64-bit integer")
    local_plan = plan if actual_seed == plan.seed else replace(plan, seed=actual_seed)
    values, source_rows, field_source_rows = _draw(local_plan, n, table_rows)
    for name in plan.fields:
        if name not in columns:
            columns.append(name)
        for index, row in enumerate(position_rows):
            row[name] = values[name][index]
            number = _number(row[name], name, index + 2)
            if name == "volume" and number <= 0:
                raise ValueError("Founder cell volumes must be positive")
            if name in {"chromosome_units", "unattached_units", "merotelic_units"} and (
                    not number.is_integer() or number > 2**23 or (name == "chromosome_units" and not number)):
                raise ValueError(f"Expected representable chromosome group count for {name}")
            if name in {"phase_index", "dna_lesions"} and not number.is_integer():
                raise ValueError(f"Founder field {name!r} must contain integer values")
            if name == "replication_fraction" and number > 1:
                raise ValueError("Founder replication fractions must not exceed one")
            if (plan.source == "synthetic" and plan.mode == "lognormal" and plan.fields[name].mean > 0
                    and plan.fields[name].zero_fraction == 0 and number == 0):
                raise ValueError(f"Founder lognormal field {name!r} underflowed to an implicit zero")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=output.parent,
                                     prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(position_rows)
        temporary = Path(stream.name)
    content_hash = fingerprint(temporary)
    if output.exists() and fingerprint(output) != content_hash:
        temporary.unlink()
        raise ValueError(f"Founder output already exists with different content: {output}")
    if output.exists():
        temporary.unlink()
    else:
        temporary.replace(output)
    totals = {name: math.fsum(_number(row[name], name, index) for index, row in enumerate(position_rows, start=2))
              for name in plan.fields}
    return FounderMaterialization(path=str(output), seed=actual_seed, source_rows=source_rows,
                                  field_source_rows=field_source_rows, input_sha256=inputs,
                                  output_sha256=fingerprint(output), totals=totals)

