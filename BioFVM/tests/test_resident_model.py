#!/usr/bin/env python3
"""Exercise the standalone resident CUDA timestep against CPU snapshots and forced events."""
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "config" / "PhysiCell_settings.xml"


def configure(directory, case, *, cpu=False):
    tree = ET.parse(SOURCE)
    config = tree.getroot()
    output = directory / (case + ("-cpu" if cpu else "-gpu"))
    config.find("save/folder").text = str(output)
    config.find("save/full_data/enable").text = "true"
    tumor = config.find("cell_definitions/cell_definition[@name='tumor']/phenotype")
    for definition in config.findall("cell_definitions/cell_definition"):
        phenotype = definition.find("phenotype")
        phenotype.find("motility/options/enabled").text = "false"
        phenotype.find("cycle/phase_transition_rates/rate").text = "0"
        for rate in phenotype.findall("death/model/death_rate"):
            rate.text = "0"
        if case in ("division", "asymmetric", "fusion", "ingest"):
            custom = definition.find("custom_data/sample")
            custom.set("conserved", "true")
            custom.text = str(int(definition.get("ID")) + 1)
    if case != "parity":
        config.find("cell_rules/rulesets/ruleset").set("enabled", "false")
        config.find("overall/max_time").text = "0"
    if case in ("division", "asymmetric"):
        tumor.find("cycle/phase_transition_rates/rate").text = "1"
    if case == "asymmetric":
        probabilities = tumor.find("cycle/standard_asymmetric_division")
        probabilities.set("enabled", "true")
        for node in probabilities:
            node.text = "1" if node.get("name") == "t_cell" else "0"
    if case in ("death", "removal"):
        model = tumor.find("death/model[@name='apoptosis']")
        model.find("death_rate").text = "1"
        if case == "removal":
            config.find("overall/dt_phenotype").text = "0.1"
            config.find("overall/max_time").text = "0.25"
            model.find("death_rate").text = "100"
            # The reference shares the apoptosis phase model across cell types.
            for apoptosis in config.findall("cell_definitions/cell_definition/phenotype/death/model[@name='apoptosis']"):
                for tag in ("phase_transition_rates", "phase_durations"):
                    old = apoptosis.find(tag)
                    if old is not None:
                        apoptosis.remove(old)
                durations = ET.SubElement(apoptosis, "phase_durations")
                ET.SubElement(durations, "duration", index="0", fixed_duration="true").text = "0.05"
    if case == "fusion":
        tumor.find("cell_interactions/fusion_rates/fusion_rate[@name='t_cell']").text = "100"
    if case == "ingest":
        tumor.find("cell_interactions/live_phagocytosis_rates/phagocytosis_rate[@name='t_cell']").text = "100"
    if case in ("springs", "attack"):
        config.find("overall/max_time").text = "0.11"
    if case == "springs":
        config.find("options/disable_automated_spring_adhesions").text = "false"
        for mechanics in config.findall("cell_definitions/cell_definition/phenotype/mechanics"):
            mechanics.find("attachment_rate").text = "100"
            mechanics.find("detachment_rate").text = "100"
            mechanics.find("maximum_number_of_attachments").text = "2"
    if case == "attack":
        interactions = tumor.find("cell_interactions")
        interactions.find("attack_rates/attack_rate[@name='t_cell']").text = "100"
        interactions.find("attack_damage_rate").text = "2"
        interactions.find("attack_duration").text = "100"
    if case == "transformation":
        tumor.find("cell_transformations/transformation_rates/transformation_rate[@name='t_cell']").text = "10"
    if case == "necrosis":
        config.find("overall/dt_phenotype").text = "0.1"
        config.find("overall/max_time").text = "0.25"
        model = tumor.find("death/model[@name='necrosis']")
        model.find("death_rate").text = "100"
        model.find("parameters/relative_rupture_volume").text = "1.01"
        model.find("parameters/unlysed_fluid_change_rate").text = "10"
    if case == "empty":
        config.find("initial_conditions/cell_positions").set("enabled", "false")
    filename = output.with_suffix(".xml")
    tree.write(filename)
    return filename, output


def load_mat(path):
    with path.open("rb") as stream:
        kind, fields, cells, imaginary, name_length = struct.unpack("<5i", stream.read(20))
        if kind != 0 or imaginary:
            raise ValueError(f"Unexpected MAT format in {path}")
        stream.read(name_length)
        return fields, cells, struct.unpack(f"<{fields * cells}d", stream.read())


def read_column(output, key):
    labels = ET.parse(output / "final.xml").findall(".//label")
    index = next(int(label.attrib["index"]) for label in labels if label.text == key)
    width, _, values = load_mat(output / "final_cells.mat")
    return values[index::width]


def run(directory, case, *, cpu=False):
    filename, output = configure(directory, case, cpu=cpu)
    env = os.environ.copy()
    env["PHYSICELL_GPU_RESIDENT"] = "0" if cpu else "1"
    env["BIOFVM_REPORT_TRANSFERS"] = "1"
    executable = ROOT / ("project" if cpu else "project_gpu")
    completed = subprocess.run([str(executable), str(filename)], cwd=ROOT,
                               env=env, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    count = re.search(r"Simulated .* with (\d+) cells", completed.stdout)
    if not count:
        raise AssertionError(completed.stdout)
    return int(count[1]), output


def main():
    with tempfile.TemporaryDirectory(prefix="physicell-resident-") as temporary:
        directory = Path(temporary)
        _, cpu = run(directory, "parity", cpu=True)
        _, gpu = run(directory, "parity")
        field_error = None
        cell_error = None
        for filename in ("final_microenvironment0.mat", "final_cells.mat"):
            reference = load_mat(cpu / filename)
            result = load_mat(gpu / filename)
            assert reference[:2] == result[:2]
            assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11)
                       for a, b in zip(reference[2], result[2])), filename
            error = max(abs(a - b) for a, b in zip(reference[2], result[2]))
            if filename == "final_cells.mat":
                cell_error = error
            else:
                field_error = error
        assert (cpu / "final_cell_neighbor_graph.txt").read_text() == (gpu / "final_cell_neighbor_graph.txt").read_text()
        print(f"CPU snapshot parity passed (field max error {field_error:g}, cell max error {cell_error:g})")

        cases = ("division", "asymmetric", "death", "removal", "necrosis", "fusion", "ingest",
                 "springs", "attack", "transformation", "empty")
        for case in cases:
            count, output = run(directory, case)
            if case in ("division", "asymmetric"):
                assert count == 64
                assert math.isclose(sum(read_column(output, "sample")), 96.0)
                if case == "asymmetric":
                    assert read_column(output, "cell_type").count(1.0) == 32
            if case == "death":
                assert count == 48
                assert sum(read_column(output, "dead")) == 16
            if case == "removal":
                assert count == 32
                _, reference = run(directory, case, cpu=True)
                assert read_column(output, "ID") == read_column(reference, "ID")
            if case == "necrosis":
                assert read_column(output, "current_phase").count(102.0) == 16
            if case in ("fusion", "ingest"):
                assert count < 48
                # The reference transfers custom mass in phagocytosis. Fusion
                # keeps the actor's custom values and discards the target's.
                expected = 96.0 if case == "ingest" else 96.0 - 2 * (48 - count)
                assert math.isclose(sum(read_column(output, "sample")), expected)
                if case == "fusion":
                    assert sum(read_column(output, "number_of_nuclei")) == 48
            if case == "springs":
                rows = (output / "final_spring_attached_cells_graph.txt").read_text().splitlines()
                edges = {int(key): set(map(int, links.strip().split(","))) if links.strip() else set()
                         for key, links in (row.split(":", maxsplit=1) for row in rows)}
                assert any(edges.values())
                assert all(len(links) <= 2 and all(actor in edges[target] for target in links)
                           for actor, links in edges.items())
            if case == "attack":
                assert max(read_column(output, "damage")) > 0.0
            if case == "transformation":
                assert read_column(output, "cell_type").count(0.0) == 0
            if case == "empty":
                assert count == 0
            print(f"Resident CUDA {case} passed ({count} cells)")


if __name__ == "__main__":
    main()
