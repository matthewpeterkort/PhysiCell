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
CPU_REFERENCE = os.environ.get("PHYSICELL_CPU_REFERENCE")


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
    if case in ("seed-v1", "seed-v2"):
        config.find("user_parameters/number_of_cells").text = "2"
        positions = config.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = case + ".csv"
        if case == "seed-v1":
            (directory / (case + ".csv")).write_text("1,2,3,0\n4,5,6,1\n")
        else:
            (directory / (case + ".csv")).write_text(
                "x,y,z,type,volume,custom:sample,migration speed,migration bias\n"
                "1,2,3,tumor,3000,8,0.31,0.8\n"
                "4,5,6,t_cell,skip,,0.41,skip\n")
            definition = config.find("cell_definitions/cell_definition[@name='tumor']")
            distributions = definition.find("initial_parameter_distributions")
            distributions.set("enabled", "true")
            distribution = ET.SubElement(distributions, "distribution", type="Uniform", check_base="false")
            ET.SubElement(distribution, "behavior").text = "volume"
            ET.SubElement(distribution, "min").text = "2800"
            ET.SubElement(distribution, "max").text = "2900"
    if case == "ingest-chain":
        t_cell = config.find("cell_definitions/cell_definition[@name='t_cell']/phenotype")
        tumor.find("cell_interactions/live_phagocytosis_rates/phagocytosis_rate[@name='t_cell']").text = "100"
        t_cell.find("cell_interactions/live_phagocytosis_rates/phagocytosis_rate[@name='macrophage']").text = "100"
        positions = config.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = "ingest-chain.csv"
        (directory / "ingest-chain.csv").write_text(
            "x,y,z,type\n28,28,0,tumor\n28.1,28,0,t_cell\n28.2,28,0,macrophage\n")
    if case == "generated":
        config.find("initial_conditions/cell_positions").set("enabled", "false")
        config.find("user_parameters/number_of_cells").text = "64"
        for axis in "xyz":
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = "12"
    if case == "field-csv":
        config.find("initial_conditions/cell_positions").set("enabled", "false")
        for axis in "xyz":
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = "3"
        for variable in config.findall("microenvironment_setup/variable"):
            params = variable.find("physical_parameter_set")
            params.find("diffusion_coefficient").text = "0"
            params.find("decay_rate").text = "0"
        field = config.find("microenvironment_setup/options/initial_condition")
        field.set("type", "csv")
        field.set("enabled", "true")
        source = directory / "field-csv.csv"
        field.find("filename").text = str(source)
        with source.open("w") as stream:
            substrates = [node.get("name") for node in config.findall("microenvironment_setup/variable")]
            stream.write(",".join(["x", "y", "z", *substrates]) + "\n")
            for z in range(3):
                for y in range(3):
                    for x in range(3):
                        index = x + 3 * y + 9 * z
                        stream.write(",".join(map(str, (x + .5, y + .5, z + .5,
                                                         *(index + s / 8 for s in range(5))))) + "\n")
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


def read_column(output, key, *, snapshot="final"):
    labels = ET.parse(output / (snapshot + ".xml")).findall(".//label")
    index = next(int(label.attrib["index"]) for label in labels if label.text == key)
    width, _, values = load_mat(output / (snapshot + "_cells.mat"))
    return values[index::width]


def run(directory, case, *, cpu=False):
    filename, output = configure(directory, case, cpu=cpu)
    env = os.environ.copy()
    env.pop("PHYSICELL_GPU_RESIDENT", None)
    env["BIOFVM_REPORT_TRANSFERS"] = "1"
    executable = Path(CPU_REFERENCE).resolve() if cpu else ROOT / "project_gpu"
    completed = subprocess.run([str(executable), str(filename)], cwd=ROOT,
                               env=env, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    count = re.search(r"Simulated .* with (\d+) cells", completed.stdout)
    if not count:
        raise AssertionError(completed.stdout)
    return int(count[1]), output


def check_initial_snapshot(cpu, gpu):
    for filename in ("initial_microenvironment0.mat", "initial_cells.mat"):
        reference = load_mat(cpu / filename)
        result = load_mat(gpu / filename)
        assert reference == result, filename
    for graph in ("cell_neighbor_graph", "attached_cells_graph", "spring_attached_cells_graph"):
        filename = f"initial_{graph}.txt"
        assert (cpu / filename).read_text() == (gpu / filename).read_text(), filename


def main():
    with tempfile.TemporaryDirectory(prefix="physicell-resident-") as temporary:
        directory = Path(temporary)
        count, gpu = run(directory, "parity")
        assert count == 48
        assert read_column(gpu, "ID") == tuple(range(48))
        _, _, field = load_mat(gpu / "final_microenvironment0.mat")
        assert all(math.isfinite(value) for value in field)
        for case in ("seed-v1", "seed-v2"):
            count, initial_gpu = run(directory, case)
            assert count == 8
            assert read_column(initial_gpu, "ID", snapshot="initial") == tuple(range(8))
            if case == "seed-v2":
                assert read_column(initial_gpu, "sample")[6] == 8.0
                assert read_column(initial_gpu, "migration_speed")[-2:] == (0.31, 0.41)
                assert all(2800 <= value <= 2900 for cell_type, value in zip(
                    read_column(initial_gpu, "cell_type", snapshot="initial"),
                    read_column(initial_gpu, "total_volume", snapshot="initial")) if cell_type == 0)
            if CPU_REFERENCE:
                _, initial_cpu = run(directory, case, cpu=True)
                check_initial_snapshot(initial_cpu, initial_gpu)
        print("Initial snapshot checks passed for both CSV versions, random placement and distributions")

        if CPU_REFERENCE:
            _, cpu = run(directory, "parity", cpu=True)
            check_initial_snapshot(cpu, gpu)
            for filename in ("final_microenvironment0.mat", "final_cells.mat"):
                reference = load_mat(cpu / filename)
                result = load_mat(gpu / filename)
                assert reference[:2] == result[:2]
                assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11)
                           for a, b in zip(reference[2], result[2])), filename
                error = max(abs(a - b) for a, b in zip(reference[2], result[2]))
                print(f"CPU parity for {filename}, max error {error:g}")
            assert (cpu / "final_cell_neighbor_graph.txt").read_text() == (gpu / "final_cell_neighbor_graph.txt").read_text()

        count, field = run(directory, "field-csv")
        assert count == 0
        width, voxels, values = load_mat(field / "initial_microenvironment0.mat")
        assert (width, voxels) == (9, 27)
        assert load_mat(field / "final_microenvironment0.mat") == (width, voxels, values)
        assert all(values[width * i + 4 + s] == i + s / 8
                   for i in range(voxels) for s in range(5))
        if CPU_REFERENCE:
            _, reference = run(directory, "field-csv", cpu=True)
            check_initial_snapshot(reference, field)
        print("File-backed initial field snapshot passed")

        count, generated = run(directory, "generated")
        assert count == 192
        assert read_column(generated, "ID", snapshot="initial") == tuple(range(192))
        assert read_column(generated, "cell_type", snapshot="initial") == (0.,) * 64 + (1.,) * 64 + (2.,) * 64
        reference = {f.name: f.read_bytes() for f in generated.iterdir() if f.suffix in (".mat", ".txt")}
        _, replay = run(directory, "generated")
        assert all((replay / name).read_bytes() == data for name, data in reference.items())
        for line in (generated / "final_cell_neighbor_graph.txt").read_text().splitlines():
            links = [int(target) for target in line.partition(":")[2].strip().split(",") if target]
            assert links == sorted(links)
        print("Device-generated seeding, ordered voxel membership, and replay passed")

        cases = ("division", "asymmetric", "death", "removal", "necrosis", "fusion", "ingest",
                 "springs", "attack", "transformation", "empty", "ingest-chain")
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
                survivors = {cell_id for cell_id, cell_type in zip(
                    read_column(output, "ID", snapshot="initial"),
                    read_column(output, "cell_type", snapshot="initial")) if cell_type != 0}
                assert set(read_column(output, "ID")) == survivors
                if CPU_REFERENCE:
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
            if case == "ingest-chain":
                assert count == 2
                assert read_column(output, "ID") == (0.0, 2.0)
            print(f"Resident CUDA {case} passed ({count} cells)")


if __name__ == "__main__":
    main()
