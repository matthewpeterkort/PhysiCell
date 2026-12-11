#!/usr/bin/env python3
"""Exercise the standalone resident CUDA timestep against CPU snapshots and forced events."""
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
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
        tumor.find("volume/fluid_change_rate").text = "0.123"
        config.find("cell_definitions/cell_definition[@name='t_cell']/phenotype/volume/fluid_change_rate").text = "0.456"
    if case == "necrosis":
        config.find("overall/dt_phenotype").text = "0.1"
        config.find("overall/max_time").text = "0.25"
        model = tumor.find("death/model[@name='necrosis']")
        model.find("death_rate").text = "100"
        model.find("parameters/relative_rupture_volume").text = "1.01"
        model.find("parameters/unlysed_fluid_change_rate").text = "10"
        model.find("parameters/lysed_fluid_change_rate").text = "0.08"
    if case in ("seed-v1", "seed-v2"):
        config.find("user_parameters/number_of_cells").text = "2"
        positions = config.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = case + ".csv"
        if case == "seed-v1":
            (directory / (case + ".csv")).write_text("1,2,3,0\n4,5,6,1\n")
        else:
            (directory / (case + ".csv")).write_text(
                "x,y,z,type,volume,custom:sample,migration speed,migration bias,anti_tumoral_factor secretion,apoptosis\n"
                "1,2,3,tumor,3000,8,0.31,0.8,3.125,0.0007\n"
                "4,5,6,t_cell,skip,,0.41,skip,skip,skip\n")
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
        for index, variable in enumerate(config.findall("microenvironment_setup/variable")):
            variable.find("initial_condition").text = str((index + 1) / 8)
        for axis in "xyz":
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = "8"
    if case in ("compact-bins", "wide-contacts"):
        for axis, extent in zip("xyz", (150, 90, 90)):
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = str(extent)
            config.find(f"domain/d{axis}").text = "30"
        positions = config.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = case + ".csv"
        if case == "wide-contacts":
            tumor.find("volume/total").text = str(4 * math.pi * 20**3 / 3)
            rows = "29,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        else:
            rows = "59,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        (directory / (case + ".csv")).write_text("x,y,z,type\n" + rows)
    if case == "transport-order":
        for axis, extent in zip("xyz", (2, 1, 1)):
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = str(extent)
            config.find(f"domain/d{axis}").text = "1"
        positions = config.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = "transport-order.csv"
        (directory / "transport-order.csv").write_text("x,y,z,type\n0.5,0.5,0.5,tumor\n")
        tumor.find("volume/total").text = "1"
        tumor.find("volume/nuclear").text = "0.3"
        variable = config.find("microenvironment_setup/variable[@name='anti_tumoral_factor']")
        variable.find("physical_parameter_set/diffusion_coefficient").text = "100"
        variable.find("physical_parameter_set/decay_rate").text = "0"
        rates = tumor.find("secretion/substrate[@name='anti_tumoral_factor']")
        rates.find("secretion_rate").text = "100"
        rates.find("secretion_target").text = "2"
    if case.startswith("field-"):
        config.find("initial_conditions/cell_positions").set("enabled", "false")
        for axis in "xyz":
            config.find(f"domain/{axis}_min").text = "0"
            config.find(f"domain/{axis}_max").text = "3"
        for variable in config.findall("microenvironment_setup/variable"):
            params = variable.find("physical_parameter_set")
            params.find("diffusion_coefficient").text = "0"
            params.find("decay_rate").text = "0"
        field = config.find("microenvironment_setup/options/initial_condition")
        matlab = case.startswith("field-matlab")
        field.set("type", "matlab" if matlab else "csv")
        field.set("enabled", "true")
        source = directory / (case + (".mat" if matlab else ".csv"))
        field.find("filename").text = str(source)
        rows = [(x + .5, y + .5, z + .5, *(x + 3 * y + 9 * z + s / 8 for s in range(5)))
                for z in range(3) for y in range(3) for x in range(3)]
        if case.endswith("-duplicate"):
            rows[-1] = rows[0]
        if matlab:
            name = b"initial\0"
            source.write_bytes(struct.pack("<5i", 0, len(rows), 8, 0, len(name)) + name +
                               b"".join(struct.pack(f"<{len(rows)}d", *column) for column in zip(*rows)))
        else:
            substrates = [node.get("name") for node in config.findall("microenvironment_setup/variable")]
            unlabeled = case == "field-csv-unlabeled"
            header = "" if unlabeled else ",".join(["x", "y", "z", *substrates]) + "\n"
            contents = header + "".join(",".join(map(str, row)) + "\n" for row in rows)
            source.write_bytes((contents.replace("\n", "\r\n") if unlabeled else contents).encode())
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


def run_model(executable, filename):
    env = os.environ.copy()
    env.pop("PHYSICELL_GPU_RESIDENT", None)
    env["BIOFVM_REPORT_TRANSFERS"] = "1"
    completed = subprocess.run([str(executable), str(filename)], cwd=ROOT,
                               env=env, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    count = re.search(r"Simulated .* with (\d+) cells", completed.stdout)
    if not count:
        raise AssertionError(completed.stdout)
    return int(count[1])


def run(directory, case, *, cpu=False):
    filename, output = configure(directory, case, cpu=cpu)
    executable = Path(CPU_REFERENCE).resolve() if cpu else ROOT / "project_gpu"
    return run_model(executable, filename), output


def contact_sets(path):
    return {int(row): {int(target) for target in targets.strip().split(",") if target}
            for row, _, targets in (line.partition(":") for line in path.read_text().splitlines())}


def linked_reference():
    binary = os.environ.get("PHYSICELL_LINKED_REFERENCE")
    expected = os.environ.get("PHYSICELL_LINKED_REFERENCE_SHA256")
    if not binary or not expected:
        raise SystemExit("Set PHYSICELL_LINKED_REFERENCE and PHYSICELL_LINKED_REFERENCE_SHA256")
    path = Path(binary).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit(f"Linked reference is not executable: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected.lower():
        raise SystemExit(f"Linked reference hash mismatch: {digest}")
    print(f"Verified linked reference SHA-256 {digest}", flush=True)
    return path


def compare_linked(reference):
    candidate = ROOT / "project_gpu"
    candidate_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert candidate_hash != hashlib.sha256(reference.read_bytes()).hexdigest(), "The two binaries are identical"
    print(f"Candidate SHA-256 {candidate_hash}", flush=True)
    with tempfile.TemporaryDirectory(prefix="physicell-linked-parity-") as temporary:
        scratch = Path(temporary)
        tree = ET.parse(ROOT / "config/scale_a100_90m.xml")
        for axis in "xyz":
            tree.find(f"domain/{axis}_max").text = "150"
        tree.find("user_parameters/number_of_cells").text = "2000"
        tree.find("overall/max_time").text = "0.30"
        tree.find("save/full_data/enable").text = "true"
        tree.find("save/full_data/interval").text = "0.10"
        old, new = scratch / "linked", scratch / "candidate"
        for executable, output in ((reference, old), (candidate, new)):
            tree.find("save/folder").text = str(output)
            model = output.with_suffix(".xml")
            tree.write(model)
            assert run_model(executable, model) == 6000
        check_initial_snapshot(old, new)
        nodes = ET.parse(new / "initial.xml").findall(".//label")
        position = int(next(node.get("index") for node in nodes if node.text == "position"))
        width, _, initial = load_mat(new / "initial_cells.mat")
        _, _, final = load_mat(new / "final_cells.mat")
        assert any(math.floor(x / 30) != math.floor(y / 30)
                   for x, y in zip(initial[position::width], final[position::width])), "No x voxel crossing"
        mat_files = sorted(path.name for path in old.glob("*.mat"))
        assert mat_files == sorted(path.name for path in new.glob("*.mat"))
        for name in mat_files:
            left, right = load_mat(old / name), load_mat(new / name)
            assert left[:2] == right[:2], name
            assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
                       for a, b in zip(left[2], right[2])), name
        graphs = sorted(path.name for path in old.glob("*graph.txt"))
        assert graphs == sorted(path.name for path in new.glob("*graph.txt"))
        assert "final_cell_neighbor_graph.txt" in graphs
        for name in graphs:
            assert contact_sets(old / name) == contact_sets(new / name), name
    print("Linked GPU reference comparison passed after voxel crossings")


def check_initial_snapshot(cpu, gpu):
    for filename in ("initial_microenvironment0.mat", "initial_cells.mat"):
        reference = load_mat(cpu / filename)
        result = load_mat(gpu / filename)
        assert reference == result, filename
    for graph in ("cell_neighbor_graph", "attached_cells_graph", "spring_attached_cells_graph"):
        filename = f"initial_{graph}.txt"
        assert (cpu / filename).read_text() == (gpu / filename).read_text(), filename


def check_rate_columns_during_population_changes(directory):
    for case in ("division", "removal"):
        filename, output = configure(directory, case)
        tree = ET.parse(filename)
        tree.find("user_parameters/number_of_cells").text = "0"
        output = output.with_name("rate-" + output.name)
        tree.find("save/folder").text = str(output)
        for axis in "xyz":
            tree.find(f"domain/{axis}_min").text = "0"
            tree.find(f"domain/{axis}_max").text = "180"
            tree.find(f"domain/d{axis}").text = "30"
        positions = tree.find("initial_conditions/cell_positions")
        positions.find("folder").text = str(directory)
        positions.find("filename").text = "rate-cells.csv"
        (directory / "rate-cells.csv").write_text(
            "x,y,z,type,anti_tumoral_factor secretion,apoptosis\n"
            "45,45,45,tumor,3.125,skip\n"
            "90,90,90,t_cell,2.25,0.0007\n"
            "135,135,135,macrophage,5.25,0.0009\n"
        )
        tumor = tree.find("cell_definitions/cell_definition[@name='tumor']/phenotype")
        if case == "division":
            tumor.find("cycle/phase_transition_rates/rate").text = "100"
        tree.write(filename)
        assert run_model(ROOT / "project_gpu", filename) == (4 if case == "division" else 2)
        actual = dict(zip(read_column(output, "ID"), zip(read_column(output, "secretion_rates"),
                                                        read_column(output, "death_rates"))))
        expected = {1: (2.25, 0.0007), 2: (5.25, 0.0009)}
        if case == "division":
            expected.update({0: (3.125, 0.0), 3: (3.125, 0.0)})
        assert actual == expected, (case, actual)
    print("Mutable rate columns passed daughter inheritance and swap-removal")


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
                assert read_column(initial_gpu, "secretion_rates")[6] == 3.125
                assert read_column(initial_gpu, "death_rates")[6] == 0.0007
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
            assert contact_sets(cpu / "final_cell_neighbor_graph.txt") == contact_sets(gpu / "final_cell_neighbor_graph.txt")

        for case in ("field-csv", "field-matlab", "field-csv-unlabeled"):
            count, field = run(directory, case)
            assert count == 0
            width, voxels, values = load_mat(field / "initial_microenvironment0.mat")
            assert (width, voxels) == (9, 27)
            assert load_mat(field / "final_microenvironment0.mat") == (width, voxels, values)
            assert all(values[width * i + 4 + s] == i + s / 8
                       for i in range(voxels) for s in range(5))
            if CPU_REFERENCE and case != "field-csv-unlabeled":
                _, reference = run(directory, case, cpu=True)
                check_initial_snapshot(reference, field)
            print(f"Initial {case} snapshot passed")

        for case in ("field-csv-duplicate", "field-matlab-duplicate"):
            filename, _ = configure(directory, case)
            result = subprocess.run([str(ROOT / "project_gpu"), str(filename)], cwd=ROOT,
                                    capture_output=True, text=True)
            assert result.returncode != 0 and "repeats the same voxel" in result.stderr, result

        count, generated = run(directory, "generated")
        assert count == 192
        width, voxels, values = load_mat(generated / "initial_microenvironment0.mat")
        assert all(values[width * i + 4 + s] == (s + 1) / 8
                   for i in range(voxels) for s in range(5))
        assert read_column(generated, "ID", snapshot="initial") == tuple(range(192))
        assert read_column(generated, "cell_type", snapshot="initial") == (0.,) * 64 + (1.,) * 64 + (2.,) * 64
        reference = {f.name: f.read_bytes() for f in generated.iterdir() if f.suffix in (".mat", ".txt")}
        _, replay = run(directory, "generated")
        assert all((replay / name).read_bytes() == data for name, data in reference.items())
        for line in (generated / "final_cell_neighbor_graph.txt").read_text().splitlines():
            links = [int(target) for target in line.partition(":")[2].strip().split(",") if target]
            assert links == sorted(links)
        print("Device-generated seeding, ordered voxel membership, and replay passed")

        count, sparse = run(directory, "compact-bins")
        assert count == 3
        graph = contact_sets(sparse / "final_cell_neighbor_graph.txt")
        assert graph[0] == {1} and graph[1] == {0}
        assert not graph.get(2)
        print("Compact mechanics contacts across a voxel boundary and empty bins passed")

        count, wide = run(directory, "wide-contacts")
        assert count == 3
        graph = contact_sets(wide / "final_cell_neighbor_graph.txt")
        positions = ((29, 44, 44), (61, 44, 44), (135, 75, 75))
        for actor, position in enumerate(positions):
            expected = {target for target, other in enumerate(positions)
                        if target != actor and math.dist(position, other) < 50}
            assert graph.get(actor, set()) == expected, (actor, expected, graph)
        expected_pressure = (1 - 32 / 40)**2 / 0.027288820670331
        pressure = read_column(wide, "pressure")
        assert all(math.isclose(value, expected_pressure, rel_tol=1e-10) for value in pressure[:2])
        assert pressure[2] == 0
        print("Wide-contact all-pairs oracle passed")

        count, transport = run(directory, "transport-order")
        width, voxels, field = load_mat(transport / "final_microenvironment0.mat")
        assert count == 1 and voxels == 2
        assert math.isclose(field[4], 1.0, rel_tol=1e-10) and field[width + 4] == 0.0
        print("Two-voxel diffusion-before-secretion contract passed")

        check_rate_columns_during_population_changes(directory)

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
                phases = read_column(output, "current_phase")
                assert phases.count(102.0) == 16
                assert all(rate == 0.08 for phase, rate in zip(phases, read_column(output, "fluid_change_rate"))
                           if phase == 102.0)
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
                assert read_column(output, "fluid_change_rate") == read_column(
                    output, "fluid_change_rate", snapshot="initial")
            if case == "empty":
                assert count == 0
            if case == "ingest-chain":
                assert count == 2
                assert read_column(output, "ID") == (0.0, 2.0)
            print(f"Resident CUDA {case} passed ({count} cells)")

        filename, _ = configure(directory, "division")
        tree = ET.parse(filename)
        tree.find("save/full_data/enable").text = "false"
        tree.write(filename)
        env = os.environ.copy()
        env.pop("PHYSICELL_GPU_CELL_CAPACITY", None)
        result = subprocess.run([str(ROOT / "project_gpu"), str(filename)], cwd=ROOT,
                                env=env, capture_output=True, text=True, check=True)
        assert re.search(r"Simulated [\d.]+ min with 64 cells", result.stdout), result.stdout

        env["PHYSICELL_GPU_CELL_CAPACITY"] = "48"
        result = subprocess.run([str(ROOT / "project_gpu"), str(filename)], cwd=ROOT,
                                env=env, capture_output=True, text=True)
        assert result.returncode != 0 and "slot or spring degree capacity exhausted" in result.stderr, result


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-linked-reference"]:
        linked_reference()
    elif sys.argv[1:] == ["--compare-linked"]:
        compare_linked(linked_reference())
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit(f"Unknown arguments: {sys.argv[1:]}")
