"""Run matched synthetic V3 neighborhood controls through the existing well API."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from physicell.assay import FieldOfView
from physicell.study import Exchange, Well, WellStudy
from physicell.study_profiles import Evidence, canonical, fingerprint, read_input
from physicell.well_observations import write_rows

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class NeighborhoodControl:
    field_layout: str
    density_factor: float
    depth_um: float
    position_assignment: str
    uptake: str

    def __post_init__(self):
        if self.field_layout not in {"mixed", "resolved"}:
            raise ValueError("Field layout must be mixed or resolved")
        if self.position_assignment not in {"fixed", "within_phase_stratum"}:
            raise ValueError("Position assignment must be fixed or within_phase_stratum")
        if self.uptake not in {"enabled", "disabled"}:
            raise ValueError("Uptake must be enabled or disabled")
        if any(not math.isfinite(value) or value <= 0 for value in (self.density_factor, self.depth_um)):
            raise ValueError("Density and depth must be positive and finite")

    @property
    def key(self):
        density = f"{self.density_factor:g}".replace(".", "p")
        depth = f"{self.depth_um:g}".replace(".", "p")
        return f"{self.field_layout}-density-{density}-depth-{depth}-{self.position_assignment}-{self.uptake}"


def control_matrix(configuration):
    """Cross field resolution, density, depth, position assignment and uptake."""
    return tuple(NeighborhoodControl(*values) for values in itertools.product(
        configuration["field_layout"], configuration["density_factor"], configuration["depth_um"],
        configuration["position_assignment"], configuration["uptake"]))


def write_plating(source, destination, *, cells, side_um, position_assignment):
    """Expand the four synthetic starting rows and permute coordinates within phase strata."""
    if type(cells) is not int or cells < 1 or not math.isfinite(side_um) or side_um <= 0:
        raise ValueError("Require a positive cell count and well side")
    with Path(source).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        states = list(reader)
    if not columns or columns[:4] != ["x", "y", "z", "type"] or not states:
        raise ValueError("The synthetic source plating must begin with x,y,z,type rows")
    if position_assignment not in {"fixed", "within_phase_stratum"}:
        raise ValueError("Unknown position assignment")

    n_x = math.ceil(math.sqrt(cells))
    n_y = math.ceil(cells / n_x)
    coordinates = [((i % n_x + 0.5) * side_um / n_x,
                    (i // n_x + 0.5) * side_um / n_y, 0.0) for i in range(cells)]
    rows = [dict(states[index % len(states)]) for index in range(cells)]
    if position_assignment == "within_phase_stratum":
        groups = {}
        for index, row in enumerate(rows):
            stratum = row.get("phase_index", "unspecified")
            groups.setdefault(stratum, []).append(index)
        for members in groups.values():
            if len(members) > 1:
                shift = max(1, len(members) // 3)
                assigned = [coordinates[index] for index in members]
                assigned = assigned[shift:] + assigned[:shift]
                for index, position in zip(members, assigned, strict=True):
                    coordinates[index] = position

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row, (x, y, z) in zip(rows, coordinates, strict=True):
            row.update(x=x, y=y, z=z)
            writer.writerow(row)
    return target.resolve()


def _field_views(side_um):
    midpoint = side_um / 2
    return tuple(FieldOfView(name=name, x=x, y=y) for name, x, y in (
        ("southwest", (0, midpoint), (0, midpoint)),
        ("southeast", (midpoint, side_um), (0, midpoint)),
        ("northwest", (0, midpoint), (midpoint, side_um)),
        ("northeast", (midpoint, side_um), (midpoint, side_um)),
    ))


def build_study(base, config_path, configuration, control, positions, *, cells):
    """Apply one input-only control to a copy of the synthetic flat-well study."""
    p, m = base.protocol, configuration["mitogen"]
    area = configuration["base_area_um2"] * cells / configuration["reference_cells"] / control.density_factor
    side = math.sqrt(area)
    volume_ml = area * control.depth_um / 1e12
    if control.field_layout == "mixed":
        mesh_xy = (1, 1)
    else:
        bins = max(1, math.ceil(side / configuration["fields"]["resolved_spacing_um"]))
        mesh_xy = (bins, bins)

    cell_settings = deepcopy(base.cell.settings)
    substrate = next(item for item in cell_settings["microenvironment_setup"]["substrates"]
                     if item["name"] == "mitogen")
    substrate["physical_parameter_set"]["diffusion_coefficient"] = m["diffusion_um2_per_min"]
    phenotype = cell_settings["cell_definitions"][0]["phenotype"]
    uptake = ([{"substrate": "mitogen", "max_rate": m["uptake_max_fmol_cell_min"],
                "half_saturation": m["uptake_half_saturation_mM"]}]
              if control.uptake == "enabled" else [])
    phenotype["metabolism"] = {"uptake": uptake}
    cell = replace(base.cell, settings=cell_settings)

    treatment = configuration["treatment_min"]
    exchanges = (
        Exchange(time_min=treatment, fraction=1, fresh_nM={"drug": "dose", "mitogen": m["initial_nM"]}),
        Exchange(time_min=m["pulse_min"], fraction=1, fresh_nM={"drug": 0, "mitogen": m["pulse_nM"]}),
        Exchange(time_min=m["washout_min"], fraction=1, fresh_nM={"drug": 0, "mitogen": m["washout_nM"]}),
    )
    evidence = Evidence(**configuration["evidence"])
    protocol = replace(
        p, name="v3-neighborhood-controls", revision="1", area_um2=area, volumes_ml=(volume_ml,),
        plated_cells=cells, treatment_min=treatment, end_min=configuration["end_min"], exchanges=exchanges,
        wells=(Well(name="pulse", replicate="synthetic", doses_nM={"drug": 0},
                    control="pulse"),), initial_nM={"drug": 0, "mitogen": m["initial_nM"]},
        replicate_inputs={}, positions=str(Path(positions).resolve()), mesh_xy=mesh_xy, evidence=evidence)
    readouts = ["current_phase", "total_volume", "chemical_pool_CCND1_mRNA", "chemical_pool_cyclin_D_CDK46",
                "chemical_pool_p27", "chemical_pool_phospho_Rb", "chemical_pool_E2F",
                "chemical_pool_cyclin_E_CDK2", "chemical_pool_cyclin_A_CDK",
                "chemical_pool_phospho_Treslin_TopBP1", "replication_progress"]
    if control.uptake == "enabled":
        readouts.append("metabolic_uptake_mitogen")
    observation = replace(
        base.observation, revision="1", interval_min=configuration["sample_interval_min"], fields=_field_views(side),
        density={"radius_um": configuration["fields"]["coverage_radius_um"],
                 "pixel_um": configuration["fields"]["pixel_um"]},
        cell_readouts=tuple(readouts), local_field_substrates=tuple(configuration["fields"]["local_substrates"]),
        transition_readouts=(), holdouts=(), sisters=None, daughter_followup=None, reporter=None, mode="whole_well",
        evidence=evidence)
    files = {**base.files, str(Path(config_path).resolve()): fingerprint(config_path)}
    return replace(base, protocol=protocol, cell=cell, observation=observation, files=files,
                   seeds=(configuration["seed"],))


def run_controls(output, *, config_path, executable, backend, revision, cells=None, capacity=None,
                 layout=None, density_factor=None, depth_um=None, position_assignment=None, uptake=None):
    config_path = Path(config_path).resolve(strict=True)
    configuration = read_input(config_path)
    base = WellStudy.from_yaml(config_path.parent / configuration["study"])
    cells = configuration["cells"] if cells is None else cells
    if type(cells) is not int or cells < 1:
        raise ValueError("The cell count must be a positive integer")
    capacity = max(configuration["capacity"], cells) if capacity is None else capacity
    choices = control_matrix(configuration)
    filters = (("field_layout", layout), ("density_factor", density_factor), ("depth_um", depth_um),
               ("position_assignment", position_assignment), ("uptake", uptake))
    choices = tuple(control for control in choices if all(value is None or getattr(control, name) == value
                                                           for name, value in filters))
    if not choices:
        raise ValueError("No controls match the selected filters")
    root = Path(output).resolve()
    root.mkdir(parents=True)
    inputs = root / "inputs"
    runs = root / "runs"
    inputs.mkdir()
    runs.mkdir()
    source = base.input_root / base.protocol.positions
    records = []
    for control in choices:
        area = configuration["base_area_um2"] * cells / configuration["reference_cells"] / control.density_factor
        positions = write_plating(source, inputs / f"{control.key}.csv", cells=cells, side_um=math.sqrt(area),
                                  position_assignment=control.position_assignment)
        study = build_study(base, config_path, configuration, control, positions, cells=cells)
        prediction = study.run(runs / control.key, executable=executable, backend=backend, revision=revision,
                               capacity=capacity, diagnostic=True)
        (prediction.parent / "control.json").write_text(canonical(asdict(control)), encoding="utf-8")
        records.append({**asdict(control), "cells": cells, "positions": str(positions),
                        "run_directory": str(prediction.parent)})
    write_rows(root / "controls.csv", records,
               columns=("field_layout", "density_factor", "depth_um", "position_assignment", "uptake",
                        "cells", "positions", "run_directory"))
    (root / "manifest.json").write_text(canonical({"config_sha256": fingerprint(config_path), "runs": records}),
                                         encoding="utf-8")
    return root / "controls.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory for all selected matched runs")
    parser.add_argument("--config", type=Path, default=HERE / "neighborhood.yaml")
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", default="host")
    parser.add_argument("--revision", required=True, help="Engine revision recorded in study.json")
    parser.add_argument("--cells", type=int, help="Override the synthetic plate size, for scale-up")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--layout", choices=("mixed", "resolved"))
    parser.add_argument("--density-factor", type=float)
    parser.add_argument("--depth-um", type=float)
    parser.add_argument("--position-assignment", choices=("fixed", "within_phase_stratum"))
    parser.add_argument("--uptake", choices=("enabled", "disabled"))
    args = parser.parse_args()
    print(run_controls(args.output, config_path=args.config, executable=args.executable, backend=args.backend,
                       revision=args.revision, cells=args.cells, capacity=args.capacity, layout=args.layout,
                       density_factor=args.density_factor, depth_um=args.depth_um,
                       position_assignment=args.position_assignment, uptake=args.uptake))


if __name__ == "__main__":
    main()
