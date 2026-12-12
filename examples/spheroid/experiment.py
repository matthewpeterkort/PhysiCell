"""Run the spheroid fixture and compare snapshots with the pinned CPU engine."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from physicell import Snapshot, run


HERE = Path(__file__).resolve().parent
CPU_REVISION = "44570c1709ea656d077878786f035928051a3c42"
SEEDS = (5, 17, 29, 41, 53, 65, 77, 89)
SCREEN_SEEDS = tuple(range(201, 241))
POSITION_ATOL = 1e-6  # µm
FIELD_ATOL = 1e-8  # dimensionless
LATTICE_SPACING_UM = 16.0
SCALE_CORE_RADIUS_UM = 500.0
DOMAIN_GROWTH_FACTOR = 1.5

# Only the attributes present in this fixture's legacy input.
XML_ATTRIBUTES = {
    "variable": ("name", "units", "ID"),
    "cell_definition": ("name", "ID"),
    "cycle": ("code", "name"),
    "rate": ("start_index", "end_index", "fixed_duration"),
    "model": ("code", "name"),
    "substrate": ("name",),
    "Dirichlet_boundary_condition": ("enabled",),
    "cell_positions": ("type", "enabled"),
    "number_of_cells": ("type",),
}
XML_ROWS = {
    "substrates": "variable",
    "cell_definitions": "cell_definition",
    "phase_transition_rates": "rate",
    "death": "model",
    "secretion": "substrate",
}


def legacy_xml(parent, key, value):
    """Serialize this fixture's shared input for the historical executable."""
    if key == "cell_rules":
        rulesets = ET.SubElement(ET.SubElement(parent, "cell_rules"), "rulesets")
        for item in value:
            ruleset = ET.SubElement(rulesets, "ruleset")
            for name in ("protocol", "version", "format", "enabled"):
                child = item[name]
                ruleset.set(name, str(child).lower() if isinstance(child, bool) else str(child))
            ET.SubElement(ruleset, "folder").text = str(item["folder"])
            ET.SubElement(ruleset, "filename").text = str(item["filename"])
        return
    if key == "substrates":
        for item in value:
            legacy_xml(parent, "variable", item)
        return
    node = ET.SubElement(parent, key)
    if isinstance(value, list):
        for item in value:
            legacy_xml(node, XML_ROWS[key], item)
    elif isinstance(value, dict):
        for name, child in value.items():
            if name in XML_ATTRIBUTES.get(key, ()):
                node.set(name, str(child).lower() if isinstance(child, bool) else str(child))
            elif name == "value":
                node.text = str(child)
            else:
                legacy_xml(node, name, child)
    else:
        node.text = str(value).lower() if isinstance(value, bool) else str(value)


def generate_lattice_csv(path, population, spacing_um=LATTICE_SPACING_UM):
    """Write the nearest lattice sites to the origin in a stable, documented order."""
    if population < 1:
        raise ValueError("population must be positive")
    if not float(spacing_um).is_integer() or spacing_um <= 0:
        raise ValueError("lattice spacing must be a positive integer number of microns")
    radius_sites = int(np.ceil((3.0 * population / (4.0 * np.pi)) ** (1.0 / 3.0))) + 4
    axes = np.arange(-radius_sites, radius_sites + 1, dtype=np.int32)
    yz_y, yz_z = np.meshgrid(axes, axes, indexing="ij")
    coordinates = []
    squared_distances = []
    for x in axes:
        d2 = x * x + yz_y * yz_y + yz_z * yz_z
        inside = d2 <= radius_sites * radius_sites
        ys, zs, distances = yz_y[inside], yz_z[inside], d2[inside]
        coordinates.append(np.column_stack((np.full(len(ys), x, dtype=np.int32), ys, zs)))
        squared_distances.append(distances)
    xyz = np.concatenate(coordinates)
    distance2 = np.concatenate(squared_distances)
    # Sites already arrive in x, y, z order. A stable distance sort keeps
    # those tie breakers without sorting three extra keys.
    order = np.argsort(distance2, kind="stable")[:population]
    selected = xyz[order]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "z", "type"))
        writer.writerows((int(x) * int(spacing_um), int(y) * int(spacing_um),
                          int(z) * int(spacing_um), "spheroid") for x, y, z in selected)
    return float(np.sqrt(np.max(distance2[order])) * spacing_um)


def prepare_model(root, *, seed, extended, rule_driven, initial_cell_file, duration_minutes,
                  snapshot_interval_minutes, summary_only, starting_radius_um):
    """Build one model shared by the two engines and write any rule inputs."""
    model = yaml.safe_load((HERE / "model.yaml").read_text())
    model["options"]["random_seed"] = seed
    if extended:
        model["overall"]["max_time"] = duration_minutes
        model["save"]["full_data"]["interval"] = snapshot_interval_minutes
        phenotype = model["cell_definitions"][0]["phenotype"]
        phenotype["cycle"]["phase_transition_rates"][0]["value"] = 0.0015
        phenotype["death"][0]["death_rate"] = 0.0005
        phenotype["motility"]["options"]["enabled"] = True
    if rule_driven:
        if not extended:
            raise ValueError("The nutrient rule scenario requires the extended spheroid model")
        root.joinpath("nutrient-depletion.csv").write_text(
            "spheroid,nutrient,decreases,apoptosis,0.0005,0.45,4,0\n"
        )
        model["cell_definitions"][0]["phenotype"]["death"][0]["death_rate"] = 0.002
        model["cell_rules"] = [{
            "protocol": "CBHG",
            "version": 3.0,
            "format": "csv",
            "enabled": True,
            "folder": str(root),
            "filename": "nutrient-depletion.csv",
        }]

    if initial_cell_file is not None:
        initial_cell_file = Path(initial_cell_file).resolve(strict=True)
        position_input = model["initial_conditions"]["cell_positions"]
        position_input["folder"] = str(initial_cell_file.parent)
        position_input["filename"] = initial_cell_file.name
    if initial_cell_file is not None and summary_only:
        if starting_radius_um is None:
            raise ValueError("A scaled input requires its measured starting radius")
        half_extent = max(120.0, math.ceil(starting_radius_um * DOMAIN_GROWTH_FACTOR / 20.0) * 20.0)
        for axis in "xyz":
            model["domain"][f"{axis}_min"] = -half_extent
            model["domain"][f"{axis}_max"] = half_extent

    return model


def write_reference(model, xml_path, cpu_dir, cpu_threads):
    """The upstream executable still consumes a settings XML file."""
    model = dict(model)
    model["save"] = {**model["save"], "folder": str(cpu_dir)}
    model["parallel"] = {"omp_num_threads": cpu_threads}
    xml = ET.Element("PhysiCell_settings")
    for key, value in model.items():
        legacy_xml(xml, key, value)
    ET.indent(xml)
    ET.ElementTree(xml).write(xml_path, encoding="utf-8", xml_declaration=True)


def run_case(root, gpu, cpu, *, cell_capacity, seed=5, extended=False, rule_driven=False,
             initial_cell_file=None, duration_minutes=360, snapshot_interval_minutes=60,
             cpu_threads=1, timeout_seconds=300, summary_only=False, core_radius_um=32.0,
             starting_radius_um=None, expected_population=None):
    root.mkdir(parents=True)
    model = prepare_model(
        root, seed=seed, extended=extended, rule_driven=rule_driven,
        initial_cell_file=initial_cell_file, duration_minutes=duration_minutes,
        snapshot_interval_minutes=snapshot_interval_minutes, summary_only=summary_only,
        starting_radius_um=starting_radius_um,
    )
    gpu_model = root / "model.yaml"
    gpu_model.write_text(yaml.safe_dump(model, sort_keys=False))
    started = perf_counter()
    gpu_run = run(
        gpu_model, output_dir=root / "cuda", executable=gpu, cwd=HERE,
        cell_capacity=cell_capacity, timeout=timeout_seconds,
    )
    gpu_wall = perf_counter() - started

    cpu_dir = root / "cpu"
    cpu_dir.mkdir()
    xml_path = root / "cpu-reference.xml"
    write_reference(model, xml_path, cpu_dir, cpu_threads)
    env = os.environ.copy()
    env.pop("PHYSICELL_GPU_RESIDENT", None)
    started = perf_counter()
    with (cpu_dir / "run.log").open("w") as log:
        result = subprocess.run([str(cpu), str(xml_path)], cwd=HERE, env=env,
                                stdout=log, stderr=subprocess.STDOUT, timeout=timeout_seconds)
    if result.returncode:
        raise RuntimeError(f"CPU run failed, see {cpu_dir / 'run.log'}")
    cpu_wall = perf_counter() - started
    cpu_names = {file.stem for file in cpu_dir.glob("output*.xml")} | {"initial", "final"}
    if cpu_names != {path.stem for path in gpu_run.snapshots}:
        raise AssertionError("CPU and CUDA snapshot names differ")
    if expected_population is not None:
        gpu_initial = next((Snapshot(path) for path in gpu_run.snapshots if path.stem == "initial"), None)
        if gpu_initial is None:
            raise AssertionError("The scaled run did not save its initial GPU snapshot")
        cpu_initial = cpu_dir / "initial.xml"
        cpu_root = ET.parse(cpu_initial).getroot()
        cpu_cells = cpu_root.find(".//simplified_data")
        cpu_initial_count = mat_rows(cpu_dir / cpu_cells.findtext("filename")).shape[0]
        if gpu_initial.cell_count != expected_population or cpu_initial_count != expected_population:
            raise AssertionError(
                f"Expected {expected_population} initial cells; CPU={cpu_initial_count}, "
                f"CUDA={gpu_initial.cell_count}"
            )
    if summary_only:
        trajectory = [
            snapshot_summary(cpu_dir / f"{path.stem}.xml", Snapshot(path), core_radius_um)
            for path in gpu_run.snapshots
        ]
    else:
        trajectory = [
            snapshot_observables(cpu_dir / f"{path.stem}.xml", Snapshot(path))
            for path in gpu_run.snapshots
        ]
    return trajectory, {"cpu_wall_s": cpu_wall, "cuda_wall_s": gpu_wall}


def mat_rows(path):
    header = struct.Struct("<5i")
    with path.open("rb") as stream:
        mode, width, count, imaginary, name_size = header.unpack(stream.read(header.size))
    offset = header.size + name_size
    if mode or imaginary or min(width, count, name_size) < 1 or (
        path.stat().st_size != offset + width * count * 8
    ):
        raise ValueError(f"Unexpected CPU MAT v4 file {path}")
    return np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(count, width))


def read_cpu_snapshot(cpu_path):
    """Return the timestamp and views into upstream MAT files."""
    cpu = ET.parse(cpu_path).getroot()
    cells_node = cpu.find(".//simplified_data")
    cells = mat_rows(cpu_path.parent / cells_node.findtext("filename"))
    columns = {}
    for label in cells_node.findall("./labels/label"):
        start, width = int(label.attrib["index"]), int(label.attrib["size"])
        columns[label.text] = cells[:, start] if width == 1 else cells[:, start:start + width]
    field = mat_rows(cpu_path.parent / cpu.findtext(".//microenvironment/domain/data/filename"))
    return float(cpu.findtext("./metadata/current_time")), columns, field


def snapshot_observables(cpu_path, gpu):
    cpu_time, columns, field = read_cpu_snapshot(cpu_path)
    if abs(cpu_time - gpu.simulation_time) > 1e-10:
        raise AssertionError(f"Snapshot times differ for {cpu_path.stem}")
    np.testing.assert_array_equal(field[:, :4], gpu.fields()[:, :4])
    return cpu_time, {
        "cpu": (columns["ID"], columns["position"], columns["dead"], field[:, 4]),
        "cuda": (gpu.cell_column("ID"), gpu.cell_column("position"),
                 gpu.cell_column("dead"), gpu.substrate("nutrient")),
    }


def summarize_frame(engine, position, dead, nutrient, core_radius_um):
    live_mask = dead == 0
    live_positions = position[live_mask]
    radius = np.linalg.norm(live_positions, axis=1)
    return {
        "engine": engine,
        "live_count": int(np.count_nonzero(live_mask)),
        "dead_count": int(len(dead) - np.count_nonzero(live_mask)),
        "live_count_within_core_radius": int(np.count_nonzero(radius <= core_radius_um)),
        "core_radius_um": core_radius_um,
        "live_radius_median_um": float(np.median(radius)) if len(radius) else None,
        "nutrient_mean": float(np.mean(nutrient)),
    }


def snapshot_summary(cpu_path, gpu, core_radius_um):
    """Summarize one large snapshot pair without retaining cell or field arrays."""
    cpu_time, columns, field = read_cpu_snapshot(cpu_path)
    if abs(cpu_time - gpu.simulation_time) > 1e-10:
        raise AssertionError(f"Snapshot times differ for {cpu_path.stem}")
    cpu_metrics = summarize_frame("cpu", columns["position"], columns["dead"], field[:, 4], core_radius_um)
    cuda_metrics = summarize_frame("cuda", gpu.cell_column("position"), gpu.cell_column("dead"),
                                   gpu.substrate("nutrient"), core_radius_um)
    return {"time_min": cpu_time, "cpu": cpu_metrics, "cuda": cuda_metrics}


def deterministic_errors(snapshots):
    results = []
    for time, cases in snapshots:
        cpu_id, cpu_pos, cpu_dead, cpu_field = cases["cpu"]
        gpu_id, gpu_pos, gpu_dead, gpu_field = cases["cuda"]
        cpu_order = np.argsort(cpu_id)
        gpu_order = np.argsort(gpu_id)
        np.testing.assert_array_equal(cpu_id[cpu_order], gpu_id[gpu_order])
        np.testing.assert_array_equal(cpu_dead[cpu_order], gpu_dead[gpu_order])
        results.append({
            "time_min": time,
            "position_max_abs_um": float(np.max(np.abs(cpu_pos[cpu_order] - gpu_pos[gpu_order]))),
            "field_max_abs": float(np.max(np.abs(cpu_field - gpu_field))),
        })
    return results


def summarize(snapshots):
    rows = []
    for time, cases in snapshots:
        for engine, (_, position, dead, field) in cases.items():
            live = position[dead == 0]
            radius = np.linalg.norm(live, axis=1)
            rows.append({
                "time_min": time,
                "engine": engine,
                "live_count": len(live),
                "dead_count": len(dead) - len(live),
                "live_count_within_32um": int(np.count_nonzero(radius <= 32)),
                "live_radius_median_um": float(np.median(radius)) if len(radius) else None,
                "nutrient_mean": float(field.mean()),
            })
    return rows


def binary_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_experiment(*, output_dir, gpu_executable, cpu_executable, seeds=None, cell_capacity=None,
                   rule_driven=False, cpu_reference_label=None, cpu_reference_revision=CPU_REVISION,
                   scale_population=None, duration_minutes=360, snapshot_interval_minutes=60,
                   cpu_threads=None, timeout_seconds=None):
    scale_mode = scale_population is not None
    seeds = tuple(seeds) if seeds is not None else ((201,) if scale_mode else SEEDS)
    if scale_mode and (scale_population < 1 or len(seeds) != 1):
        raise ValueError("Scale mode requires a positive population and one seed")
    rule_driven = rule_driven or scale_mode
    if cell_capacity is None:
        cell_capacity = 2 * scale_population if scale_mode else 256
    if cpu_threads is None:
        cpu_threads = 12 if scale_mode else 1
    if timeout_seconds is None:
        timeout_seconds = 7200 if scale_mode else 300
    if cell_capacity < (scale_population if scale_mode else 1) or cpu_threads < 1:
        raise ValueError("Cell capacity must cover the initial population and CPU threads must be positive")
    if any(value <= 0 or not math.isfinite(value)
           for value in (duration_minutes, snapshot_interval_minutes, timeout_seconds)):
        raise ValueError("Duration, snapshot interval, and timeout must be positive and finite")

    output = Path(output_dir).resolve()
    gpu = Path(gpu_executable).resolve(strict=True)
    cpu = Path(cpu_executable).resolve(strict=True)
    output.mkdir(parents=True)
    short, short_wall = run_case(output / "deterministic", gpu, cpu,
                                 cell_capacity=256 if scale_mode else cell_capacity,
                                 timeout_seconds=timeout_seconds)
    errors = deterministic_errors(short)
    passed = all(row["position_max_abs_um"] <= POSITION_ATOL and row["field_max_abs"] <= FIELD_ATOL
                 for row in errors)
    report = {
        "cpu_reference_revision": cpu_reference_revision,
        "cpu_reference_label": cpu_reference_label or cpu_reference_revision,
        "cpu_sha256": binary_hash(cpu),
        "cuda_sha256": binary_hash(gpu),
        "cell_capacity": cell_capacity,
        "scenario": "nutrient-depletion-apoptosis" if rule_driven else "synthetic-spheroid",
        "seeds": list(seeds),
        "deterministic": {
            "pass": passed,
            "position_atol_um": POSITION_ATOL,
            "field_atol": FIELD_ATOL,
            "trajectory": errors,
            **short_wall,
        },
        "ensemble": {},
    }
    report_path = output / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise AssertionError(f"Deterministic parity failed, see {report_path}")

    if scale_mode:
        generated_cells = output / "scale-input" / "cells.csv"
        generated_cells.parent.mkdir()
        starting_radius = generate_lattice_csv(generated_cells, scale_population)
        scale_seed = seeds[0]
        snapshots, wall = run_case(
            output / f"scale-seed-{scale_seed}", gpu, cpu, cell_capacity=cell_capacity,
            seed=scale_seed, extended=True, rule_driven=True, initial_cell_file=generated_cells,
            duration_minutes=duration_minutes, snapshot_interval_minutes=snapshot_interval_minutes,
            cpu_threads=cpu_threads, timeout_seconds=timeout_seconds, summary_only=True,
            core_radius_um=SCALE_CORE_RADIUS_UM, starting_radius_um=starting_radius,
            expected_population=scale_population,
        )
        report["scale"] = {
            "starting_population": scale_population,
            "seed": scale_seed,
            "lattice_spacing_um": LATTICE_SPACING_UM,
            "starting_radius_um": starting_radius,
            "core_radius_um": SCALE_CORE_RADIUS_UM,
            "duration_minutes": duration_minutes,
            "snapshot_interval_minutes": snapshot_interval_minutes,
            "cpu_threads": cpu_threads,
            "timeout_seconds": timeout_seconds,
            "cell_capacity": cell_capacity,
            "input_csv_sha256": binary_hash(generated_cells),
            "trajectory": snapshots,
            **wall,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        return report

    for seed in seeds:
        snapshots, wall = run_case(
            output / f"seed-{seed}", gpu, cpu,
            cell_capacity=cell_capacity, seed=seed, extended=True, rule_driven=rule_driven,
            duration_minutes=duration_minutes,
            snapshot_interval_minutes=snapshot_interval_minutes,
            cpu_threads=cpu_threads, timeout_seconds=timeout_seconds,
        )
        report["ensemble"][str(seed)] = {"trajectory": summarize(snapshots), **wall}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True, help="Pinned CPU reference executable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cell-capacity", type=int,
                        help="CUDA cell slots (defaults to 256 small-run slots or 2x scale population)")
    parser.add_argument("--scale-population", type=int,
                        help="Run one rule-driven scale case from this many nearest 16 µm lattice sites")
    parser.add_argument("--duration-minutes", type=float, default=360.0,
                        help="Duration for extended and scale runs (default: 360)")
    parser.add_argument("--snapshot-interval-minutes", type=float, default=60.0,
                        help="Full snapshot interval for extended and scale runs (default: 60)")
    parser.add_argument("--cpu-threads", type=int,
                        help="OpenMP threads for the CPU reference (default: 12 for scale runs, 1 otherwise)")
    parser.add_argument("--timeout-seconds", type=float,
                        help="Per-engine timeout (default: 7200 for scale runs, 300 otherwise)")
    parser.add_argument("--rule-driven", action="store_true",
                        help="Enable nutrient-depletion CBHG apoptosis in the six-hour ensemble")
    parser.add_argument("--cpu-reference-label",
                        help="Record the CPU source label, revision, or upstream version")
    parser.add_argument("--cpu-reference-revision", default=CPU_REVISION)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--short-only", action="store_true")
    cases.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    scale_mode = args.scale_population is not None
    default_seeds = SCREEN_SEEDS if args.rule_driven else SEEDS
    report = run_experiment(
        output_dir=args.out,
        gpu_executable=args.gpu,
        cpu_executable=args.cpu,
        seeds=() if args.short_only else (args.seeds or ((201,) if scale_mode else default_seeds)),
        cell_capacity=args.cell_capacity,
        rule_driven=args.rule_driven,
        cpu_reference_label=args.cpu_reference_label,
        cpu_reference_revision=args.cpu_reference_revision,
        scale_population=args.scale_population,
        duration_minutes=args.duration_minutes,
        snapshot_interval_minutes=args.snapshot_interval_minutes,
        cpu_threads=args.cpu_threads,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(report["scale" if scale_mode else "deterministic"], indent=2))
