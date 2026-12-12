"""Run the spheroid fixture and compare snapshots with the pinned CPU engine."""

import argparse
import hashlib
import json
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
POSITION_ATOL = 1e-6  # µm
FIELD_ATOL = 1e-8  # dimensionless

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


def run_case(root, gpu, cpu, *, cell_capacity, seed=5, extended=False):
    root.mkdir(parents=True)
    model = yaml.safe_load((HERE / "model.yaml").read_text())
    model["options"]["random_seed"] = seed
    if extended:
        model["overall"]["max_time"] = 360
        model["save"]["full_data"]["interval"] = 60
        phenotype = model["cell_definitions"][0]["phenotype"]
        phenotype["cycle"]["phase_transition_rates"][0]["value"] = 0.0015
        phenotype["death"][0]["death_rate"] = 0.0005
        phenotype["motility"]["options"]["enabled"] = True

    gpu_model = root / "model.yaml"
    gpu_model.write_text(yaml.safe_dump(model, sort_keys=False))
    started = perf_counter()
    gpu_run = run(
        gpu_model, output_dir=root / "cuda", executable=gpu, cwd=HERE,
        cell_capacity=cell_capacity, timeout=300,
    )
    gpu_wall = perf_counter() - started

    cpu_dir = root / "cpu"
    cpu_dir.mkdir()
    model["save"]["folder"] = str(cpu_dir)
    xml = ET.Element("PhysiCell_settings")
    for key, value in model.items():
        legacy_xml(xml, key, value)
    xml_path = root / "cpu-reference.xml"
    ET.indent(xml)
    ET.ElementTree(xml).write(xml_path, encoding="utf-8", xml_declaration=True)
    env = os.environ.copy()
    env.pop("PHYSICELL_GPU_RESIDENT", None)
    started = perf_counter()
    with (cpu_dir / "run.log").open("w") as log:
        result = subprocess.run([str(cpu), str(xml_path)], cwd=HERE, env=env,
                                stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if result.returncode:
        raise RuntimeError(f"CPU run failed, see {cpu_dir / 'run.log'}")
    cpu_wall = perf_counter() - started
    cpu_names = {file.stem for file in cpu_dir.glob("output*.xml")} | {"initial", "final"}
    if cpu_names != {path.stem for path in gpu_run.snapshots}:
        raise AssertionError("CPU and CUDA snapshot names differ")
    return [
        snapshot_observables(cpu_dir / f"{path.stem}.xml", Snapshot(path))
        for path in gpu_run.snapshots
    ], {"cpu_wall_s": cpu_wall, "cuda_wall_s": gpu_wall}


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


def snapshot_observables(cpu_path, gpu):
    cpu = ET.parse(cpu_path).getroot()
    cpu_time = float(cpu.findtext("./metadata/current_time"))
    if abs(cpu_time - gpu.simulation_time) > 1e-10:
        raise AssertionError(f"Snapshot times differ for {cpu_path.stem}")
    cells_node = cpu.find(".//simplified_data")
    labels = {item.text: (int(item.attrib["index"]), int(item.attrib["size"]))
              for item in cells_node.findall("./labels/label")}
    cells = mat_rows(cpu_path.parent / cells_node.findtext("filename"))

    def cpu_column(name):
        index, width = labels[name]
        return cells[:, index] if width == 1 else cells[:, index:index + width]

    field = mat_rows(cpu_path.parent / cpu.findtext(".//microenvironment/domain/data/filename"))
    np.testing.assert_array_equal(field[:, :4], gpu.fields()[:, :4])
    return cpu_time, {
        "cpu": (cpu_column("ID"), cpu_column("position"), cpu_column("dead"), field[:, 4]),
        "cuda": (gpu.cell_column("ID"), gpu.cell_column("position"),
                 gpu.cell_column("dead"), gpu.substrate("nutrient")),
    }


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


def run_experiment(*, output_dir, gpu_executable, cpu_executable, seeds=SEEDS, cell_capacity=256):
    output = Path(output_dir).resolve()
    gpu = Path(gpu_executable).resolve(strict=True)
    cpu = Path(cpu_executable).resolve(strict=True)
    output.mkdir(parents=True)
    short, short_wall = run_case(output / "deterministic", gpu, cpu, cell_capacity=cell_capacity)
    errors = deterministic_errors(short)
    passed = all(row["position_max_abs_um"] <= POSITION_ATOL and row["field_max_abs"] <= FIELD_ATOL
                 for row in errors)
    report = {
        "cpu_reference_revision": CPU_REVISION,
        "cpu_sha256": binary_hash(cpu),
        "cuda_sha256": binary_hash(gpu),
        "cell_capacity": cell_capacity,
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

    for seed in seeds:
        snapshots, wall = run_case(
            output / f"seed-{seed}", gpu, cpu,
            cell_capacity=cell_capacity, seed=seed, extended=True,
        )
        report["ensemble"][str(seed)] = {"trajectory": summarize(snapshots), **wall}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True, help=f"project built from {CPU_REVISION}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cell-capacity", type=int, default=256)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--short-only", action="store_true")
    cases.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    report = run_experiment(
        output_dir=args.out,
        gpu_executable=args.gpu,
        cpu_executable=args.cpu,
        seeds=() if args.short_only else args.seeds,
        cell_capacity=args.cell_capacity,
    )
    print(json.dumps(report["deterministic"], indent=2))
