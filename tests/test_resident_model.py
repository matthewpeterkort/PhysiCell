#!/usr/bin/env python3
"""Exercise the standalone CUDA timestep with snapshot and forced-event checks."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "config/settings.yaml"


def read_model(filename):
    return yaml.load(filename.read_text(), Loader=yaml.BaseLoader)


def write_model(model, filename):
    filename.write_text(yaml.safe_dump(model, sort_keys=False))


def named(items, name):
    return next(item for item in items if item["name"] == name)


def check_yaml_errors(directory):
    model = directory / "invalid.yaml"
    for contents, diagnostic in (
        ("domain: {}\ndomain: {}\n", "duplicate key domain"),
        ("overall: [\n", "YAML line"),
        ("overall: {max_time: bogus}\n", "expected a finite number"),
        ("overall: {max_time: 1}\n", "missing required field domain"),
    ):
        model.write_text(contents)
        run = subprocess.run([str(ROOT / "project_gpu"), str(model)], cwd=ROOT,
                             capture_output=True, text=True)
        assert run.returncode != 0 and diagnostic in run.stderr, run

    for option, value in (("gpu_mechanics_bin_width", "17"), ("gpu_spring_degree", "0"),
                          ("gpu_mechanics_work", "slab")):
        config = read_model(SOURCE)
        config["options"][option] = value
        write_model(config, model)
        run = subprocess.run([str(ROOT / "project_gpu"), str(model)], cwd=ROOT,
                             capture_output=True, text=True)
        assert run.returncode != 0 and f"options.{option}" in run.stderr, run


def configure(directory, case):
    config = read_model(SOURCE)
    definitions = config["cell_definitions"]
    output = directory / (case + "-gpu")
    config["save"]["folder"] = str(output)
    config["save"]["full_data"]["enable"] = "true"
    tumor = named(config["cell_definitions"], "tumor")["phenotype"]
    for definition in definitions:
        phenotype = definition["phenotype"]
        phenotype["motility"]["options"]["enabled"] = "false"
        phenotype["cycle"]["phase_transition_rates"][0]["value"] = "0"
        for model in phenotype["death"]:
            model["death_rate"] = "0"
        if case in ("division", "asymmetric", "fusion", "ingest"):
            custom = definition["custom_data"]["sample"]
            custom["conserved"] = "true"
            custom["value"] = str(int(definition["ID"]) + 1)
    if case != "parity":
        config["cell_rules"][0]["enabled"] = "false"
        config["overall"]["max_time"] = "0"
    if case in ("division", "asymmetric"):
        tumor["cycle"]["phase_transition_rates"][0]["value"] = "1"
    if case == "asymmetric":
        probabilities = tumor["cycle"]["standard_asymmetric_division"]
        probabilities["enabled"] = "true"
        for probability in probabilities["probabilities"]:
            probability["value"] = "1" if probability["name"] == "t_cell" else "0"
    if case in ("death", "removal"):
        model = named(tumor["death"], "apoptosis")
        model["death_rate"] = "1"
        if case == "removal":
            config["overall"]["dt_phenotype"] = "0.1"
            config["overall"]["max_time"] = "0.25"
            model["death_rate"] = "100"
            # The reference shares the apoptosis phase model across cell types.
            for definition in definitions:
                apoptosis = named(definition["phenotype"]["death"], "apoptosis")
                apoptosis.pop("phase_transition_rates", None)
                apoptosis["phase_durations"] = [{"index": "0", "fixed_duration": "true", "value": "0.05"}]
    if case == "death-template-isolation":
        config["overall"]["dt_phenotype"] = "0.1"
        config["overall"]["max_time"] = "0.25"
        for cell_type, duration in (("tumor", "0.05"), ("t_cell", "10")):
            definition = named(definitions, cell_type)
            death = named(definition["phenotype"]["death"], "apoptosis")
            death["death_rate"] = "100"
            death.pop("phase_transition_rates", None)
            death["phase_durations"] = [{"index": "0", "fixed_duration": "true", "value": duration}]
    if case == "fusion":
        named(tumor["cell_interactions"]["fusion_rates"], "t_cell")["value"] = "100"
    if case == "ingest":
        named(tumor["cell_interactions"]["live_phagocytosis_rates"], "t_cell")["value"] = "100"
    if case in ("springs", "attack"):
        config["overall"]["max_time"] = "0.11"
    if case == "springs":
        config["options"]["disable_automated_spring_adhesions"] = "false"
        for definition in definitions:
            mechanics = definition["phenotype"]["mechanics"]
            mechanics["attachment_rate"] = "100"
            mechanics["detachment_rate"] = "100"
            mechanics["maximum_number_of_attachments"] = "2"
    if case == "attack":
        interactions = tumor["cell_interactions"]
        named(interactions["attack_rates"], "t_cell")["value"] = "100"
        interactions["attack_damage_rate"] = "2"
        interactions["attack_duration"] = "100"
    if case == "transformation":
        named(tumor["cell_transformations"]["transformation_rates"], "t_cell")["value"] = "10"
        tumor["volume"]["fluid_change_rate"] = "0.123"
        named(config["cell_definitions"], "t_cell")["phenotype"]["volume"]["fluid_change_rate"] = "0.456"
    if case == "necrosis":
        config["overall"]["dt_phenotype"] = "0.1"
        config["overall"]["max_time"] = "0.25"
        model = named(tumor["death"], "necrosis")
        model["death_rate"] = "100"
        model["parameters"]["relative_rupture_volume"] = "1.01"
        model["parameters"]["unlysed_fluid_change_rate"] = "10"
        model["parameters"]["lysed_fluid_change_rate"] = "0.08"
    if case in ("seed-v1", "seed-v2"):
        config["user_parameters"]["number_of_cells"]["value"] = "2"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = case + ".csv"
        if case == "seed-v1":
            (directory / (case + ".csv")).write_text("1,2,3,0\n4,5,6,1\n")
        else:
            (directory / (case + ".csv")).write_text(
                "x,y,z,type,volume,custom:sample,migration speed,migration bias,anti_tumoral_factor secretion,apoptosis\n"
                "1,2,3,tumor,3000,8,0.31,0.8,3.125,0.0007\n"
                "4,5,6,t_cell,skip,,0.41,skip,skip,skip\n")
            definition = named(config["cell_definitions"], "tumor")
            distributions = definition["initial_parameter_distributions"]
            distributions["enabled"] = "true"
            distributions["distributions"] = [
                {"type": "Uniform", "check_base": "false", "behavior": "volume", "min": "2800", "max": "2900"}
            ]
    if case == "ingest-chain":
        t_cell = named(config["cell_definitions"], "t_cell")["phenotype"]
        named(tumor["cell_interactions"]["live_phagocytosis_rates"], "t_cell")["value"] = "100"
        named(t_cell["cell_interactions"]["live_phagocytosis_rates"], "macrophage")["value"] = "100"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = "ingest-chain.csv"
        (directory / "ingest-chain.csv").write_text(
            "x,y,z,type\n28,28,0,tumor\n28.1,28,0,t_cell\n28.2,28,0,macrophage\n")
    if case == "generated":
        config["initial_conditions"]["cell_positions"]["enabled"] = "false"
        config["user_parameters"]["number_of_cells"]["value"] = "64"
        for index, variable in enumerate(config["microenvironment_setup"]["substrates"]):
            variable["initial_condition"] = str((index + 1) / 8)
        for axis in "xyz":
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = "8"
    if case in ("compact-bins", "wide-contacts"):
        for axis, extent in zip("xyz", (150, 90, 90)):
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = str(extent)
            config["domain"][f"d{axis}"] = "30"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = case + ".csv"
        if case == "wide-contacts":
            tumor["volume"]["total"] = str(4 * math.pi * 20**3 / 3)
            rows = "29,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        else:
            rows = "59,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        (directory / (case + ".csv")).write_text("x,y,z,type\n" + rows)
    if case in ("transport-order", "transport-shared"):
        for axis, extent in zip("xyz", (2, 1, 1)):
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = str(extent)
            config["domain"][f"d{axis}"] = "1"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = case + ".csv"
        rows = "x,y,z,type\n0.5,0.5,0.5,tumor\n"
        tumor["volume"]["total"] = "1"
        tumor["volume"]["nuclear"] = "0.3"
        variable = named(config["microenvironment_setup"]["substrates"], "anti_tumoral_factor")
        variable["physical_parameter_set"]["diffusion_coefficient"] = "100"
        variable["physical_parameter_set"]["decay_rate"] = "0"
        rates = named(tumor["secretion"], "anti_tumoral_factor")
        rates["secretion_rate"] = "100"
        rates["secretion_target"] = "2"
        if case == "transport-shared":
            rows += "0.6,0.5,0.5,t_cell\n"
            t_cell = named(definitions, "t_cell")["phenotype"]
            t_cell["volume"].update(total="1", nuclear="0.3")
            rates = named(t_cell["secretion"], "anti_tumoral_factor")
            rates.update(secretion_rate="100", secretion_target="0", uptake_rate="0")
        (directory / positions["filename"]).write_text(rows)
    if case.startswith("field-"):
        config["initial_conditions"]["cell_positions"]["enabled"] = "false"
        for axis in "xyz":
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = "3"
        for variable in config["microenvironment_setup"]["substrates"]:
            params = variable["physical_parameter_set"]
            params["diffusion_coefficient"] = "0"
            params["decay_rate"] = "0"
        field = config["microenvironment_setup"]["options"]["initial_condition"]
        matlab = case.startswith("field-matlab")
        field["type"] = "matlab" if matlab else "csv"
        field["enabled"] = "true"
        source = directory / (case + (".mat" if matlab else ".csv"))
        field["filename"] = str(source)
        rows = [(x + .5, y + .5, z + .5, *(x + 3 * y + 9 * z + s / 8 for s in range(5)))
                for z in range(3) for y in range(3) for x in range(3)]
        if case.endswith("-duplicate"):
            rows[-1] = rows[0]
        if case.endswith("-outside"):
            rows[-1] = (4.0, *rows[-1][1:])
        if case.endswith("-nonfinite"):
            rows[-1] = (*rows[-1][:-1], math.nan)
        if matlab:
            name = b"initial\0"
            source.write_bytes(struct.pack("<5i", 0, len(rows), 8, 0, len(name)) + name +
                               b"".join(struct.pack(f"<{len(rows)}d", *column) for column in zip(*rows)))
        else:
            substrates = [node.get("name") for node in config["microenvironment_setup"]["substrates"]]
            unlabeled = case == "field-csv-unlabeled"
            header = "" if unlabeled else ",".join(["x", "y", "z", *substrates]) + "\n"
            contents = header + "".join(",".join(map(str, row)) + "\n" for row in rows)
            source.write_bytes((contents.replace("\n", "\r\n") if unlabeled else contents).encode())
    if case == "empty":
        config["initial_conditions"]["cell_positions"]["enabled"] = "false"
    filename = output.with_suffix(".yaml")
    write_model(config, filename)
    return filename, output


def load_mat(path):
    with path.open("rb") as stream:
        kind, fields, cells, imaginary, name_length = struct.unpack("<5i", stream.read(20))
        if kind != 0 or imaginary:
            raise ValueError(f"Unexpected MAT format in {path}")
        stream.read(name_length)
        return fields, cells, struct.unpack(f"<{fields * cells}d", stream.read())


def read_manifest(output, snapshot):
    manifest = json.loads((output / (snapshot + ".json")).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    return manifest


def read_column(output, key, *, snapshot="final"):
    cells = read_manifest(output, snapshot)["cells"]
    index = next(label["index"] for label in cells["columns"] if label["name"] == key)
    width, _, values = load_mat(output / cells["file"])
    return values[index::width]


def run_model(executable, filename):
    env = os.environ.copy()
    env["BIOFVM_REPORT_TRANSFERS"] = "1"
    command = [str(executable), str(filename)]
    completed = subprocess.run([*command, "--snapshot-format", "legacy"], cwd=ROOT,
                               env=env, capture_output=True, text=True)
    # A pinned build predating format selection already writes full matrices.
    if (completed.returncode and executable != ROOT / "project_gpu" and
            completed.stderr.startswith("Usage:") and "--snapshot-format" not in completed.stderr):
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    count = re.search(r"Simulated .* with (\d+) cells", completed.stdout)
    if not count:
        raise AssertionError(completed.stdout)
    return int(count[1])


def run(directory, case):
    filename, output = configure(directory, case)
    return run_model(ROOT / "project_gpu", filename), output


def check_snapshot_write_error(directory):
    filename, _ = configure(directory, "generated")
    failed_output = directory / "async-write-error"
    (failed_output / "final_cells.mat").mkdir(parents=True)
    command = [str(ROOT / "project_gpu"), str(filename), "--run-dir", str(failed_output)]
    failed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0 and "Cannot open snapshot payload" in failed.stderr, failed
    assert str(failed_output / "final_cells.mat") in failed.stderr, failed
    assert not (failed_output / "final.json").exists()
    assert not (failed_output / "run.json").exists()
    print("Default CUDA snapshot writer propagates write errors")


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
        config = read_model(ROOT / "tests/fixtures/fixed-90m.yaml")
        for axis in "xyz":
            config["domain"][f"{axis}_max"] = "150"
        config["user_parameters"]["number_of_cells"]["value"] = "2000"
        config["overall"]["max_time"] = "0.30"
        config["save"]["full_data"]["enable"] = "true"
        config["save"]["full_data"]["interval"] = "0.10"
        old, new = scratch / "linked", scratch / "candidate"
        for executable, output in ((reference, old), (candidate, new)):
            config["save"]["folder"] = str(output)
            model = output.with_suffix(".yaml")
            write_model(config, model)
            assert run_model(executable, model) == 6000
        check_initial_snapshot(old, new)
        manifests = sorted(path.stem for path in new.glob("*.json"))
        assert "initial" in manifests and "final" in manifests
        assert manifests == sorted(path.stem for path in old.glob("*.json"))
        for name in manifests:
            manifest = read_manifest(new, name)
            assert manifest == read_manifest(old, name), name
            width, count, _ = load_mat(new / manifest["cells"]["file"])
            assert (manifest["cells"]["width"], manifest["cells"]["count"]) == (width, count)
            for filename in (manifest["mesh"]["file"], manifest["fields"]["file"], *manifest["graphs"].values()):
                assert (new / filename).is_file(), filename
        position = next(column["index"] for column in read_manifest(new, "initial")["cells"]["columns"]
                        if column["name"] == "position")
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


def check_initial_snapshot(reference_directory, candidate_directory):
    for filename in ("initial_microenvironment0.mat", "initial_cells.mat"):
        reference = load_mat(reference_directory / filename)
        result = load_mat(candidate_directory / filename)
        assert reference == result, filename
    for graph in ("cell_neighbor_graph", "attached_cells_graph", "spring_attached_cells_graph"):
        filename = f"initial_{graph}.txt"
        assert (reference_directory / filename).read_bytes() == (candidate_directory / filename).read_bytes(), filename


def check_rate_columns_during_population_changes(directory):
    for case in ("division", "removal"):
        filename, output = configure(directory, case)
        config = read_model(filename)
        config["user_parameters"]["number_of_cells"]["value"] = "0"
        output = output.with_name("rate-" + output.name)
        config["save"]["folder"] = str(output)
        for axis in "xyz":
            config["domain"][f"{axis}_min"] = "0"
            config["domain"][f"{axis}_max"] = "180"
            config["domain"][f"d{axis}"] = "30"
        positions = config["initial_conditions"]["cell_positions"]
        positions["folder"] = str(directory)
        positions["filename"] = "rate-cells.csv"
        (directory / "rate-cells.csv").write_text(
            "x,y,z,type,anti_tumoral_factor secretion,apoptosis\n"
            "45,45,45,tumor,3.125,skip\n"
            "90,90,90,t_cell,2.25,0.0007\n"
            "135,135,135,macrophage,5.25,0.0009\n"
        )
        tumor = named(config["cell_definitions"], "tumor")["phenotype"]
        if case == "division":
            tumor["cycle"]["phase_transition_rates"][0]["value"] = "100"
        write_model(config, filename)
        assert run_model(ROOT / "project_gpu", filename) == (4 if case == "division" else 2)
        actual = dict(zip(read_column(output, "ID"), zip(read_column(output, "secretion_rates"),
                                                        read_column(output, "death_rates"))))
        expected = {1: (2.25, 0.0007), 2: (5.25, 0.0009)}
        if case == "division":
            expected.update({0: (3.125, 0.0), 3: (3.125, 0.0)})
        assert actual == expected, (case, actual)
    print("Mutable rate columns passed daughter inheritance and swap-removal")


def check_removal_order(directory):
    """Exercise tail chains, simultaneous births and a partial last CUDA block."""
    filename, output = configure(directory, "removal")
    config = read_model(filename)
    config["user_parameters"]["number_of_cells"]["value"] = "0"
    config["overall"]["max_time"] = "0"
    config["options"]["disable_automated_spring_adhesions"] = "true"
    for axis in "xyz":
        config["domain"].update({f"{axis}_min": "0", f"{axis}_max": "600", f"d{axis}": "30"})
    positions = config["initial_conditions"]["cell_positions"]
    positions.update(folder=str(directory), filename="vacancies.csv")
    t_cell = named(config["cell_definitions"], "t_cell")["phenotype"]
    t_cell["cycle"]["phase_transition_rates"][0]["value"] = "100"
    for count, removed, divide in (
        (10, {1, 6, 7, 9}, set()),
        (267, {i for i in range(267) if i % 3 != 0}, {0, 3, 240}),
        (131, set(range(131)), set()),
    ):
        target = output.with_name(f"vacancies-{count}")
        config["save"]["folder"] = str(target)
        with (directory / positions["filename"]).open("w") as stream:
            stream.write("x,y,z,type,anti_tumoral_factor secretion\n")
            for i in range(count):
                kind = "tumor" if i in removed else "t_cell" if i in divide else "macrophage"
                stream.write(f"{45 + 48 * (i % 10)},{45 + 48 * (i // 10 % 10)},{45 + 48 * (i // 100)},{kind},{i + 1}\n")
        write_model(config, filename)
        # CPU semantics append daughters, then swap each victim with the
        # current last cell. A later victim may have already moved.
        ids = list(range(count + len(divide)))
        sources = list(range(count)) + sorted(divide)
        for victim in sorted(removed):
            slot = ids.index(victim)
            ids[slot] = ids[-1]
            ids.pop()
        assert run_model(ROOT / "project_gpu", filename) == len(ids)
        assert read_column(target, "ID") == tuple(ids)
        assert read_column(target, "secretion_rates") == tuple(sources[i] + 1 for i in ids)
    print("Ordered removal chains and simultaneous division passed")


def main():
    with tempfile.TemporaryDirectory(prefix="physicell-resident-") as temporary:
        directory = Path(temporary)
        check_yaml_errors(directory)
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
        print("Initial snapshot checks passed for both CSV versions, random placement and distributions")
        check_snapshot_write_error(directory)

        for case in ("field-csv", "field-matlab", "field-csv-unlabeled"):
            count, field = run(directory, case)
            assert count == 0
            width, voxels, values = load_mat(field / "initial_microenvironment0.mat")
            assert (width, voxels) == (9, 27)
            assert load_mat(field / "final_microenvironment0.mat") == (width, voxels, values)
            assert all(values[width * i + 4 + s] == i + s / 8
                       for i in range(voxels) for s in range(5))
            print(f"Initial {case} snapshot passed")

        for case in ("field-csv-duplicate", "field-matlab-duplicate"):
            filename, _ = configure(directory, case)
            result = subprocess.run([str(ROOT / "project_gpu"), str(filename)], cwd=ROOT,
                                    capture_output=True, text=True)
            assert result.returncode != 0 and "repeats the same voxel" in result.stderr, result

        for case, message in (("field-csv-outside", "outside the configured domain"),
                              ("field-matlab-nonfinite", "requires finite concentrations")):
            filename, _ = configure(directory, case)
            result = subprocess.run([str(ROOT / "project_gpu"), str(filename)], cwd=ROOT,
                                    capture_output=True, text=True)
            assert result.returncode == 1 and message in result.stderr, result

        filename, _ = configure(directory, "generated")
        fixed = read_model(filename)
        field_config = fixed["microenvironment_setup"]
        field_config["substrates"][0]["Dirichlet_boundary_condition"]["enabled"] = True
        field_config["substrates"][0]["Dirichlet_options"] = []
        fixed_path = directory / "fixed-boundary.yaml"
        write_model(fixed, fixed_path)
        result = subprocess.run([str(ROOT / "project_gpu"), str(fixed_path)], cwd=ROOT,
                                capture_output=True, text=True)
        assert result.returncode == 1 and "without fixed boundaries" in result.stderr, result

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

        count, transport = run(directory, "transport-shared")
        width, voxels, field = load_mat(transport / "final_microenvironment0.mat")
        assert count == 2 and voxels == 2
        # With dt = 0.01 and unit cell and voxel volumes, the first cell produces 1
        # and the second divides it by 2. Reversing the order would produce 1.
        assert math.isclose(field[4], 0.5, rel_tol=1e-10) and field[width + 4] == 0.0
        print("Shared-voxel resident secretion order passed")

        check_rate_columns_during_population_changes(directory)
        check_removal_order(directory)

        cases = ("division", "asymmetric", "death", "removal", "necrosis", "fusion", "ingest",
                 "springs", "attack", "transformation", "empty", "ingest-chain", "death-template-isolation")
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
            if case == "death-template-isolation":
                assert count == 32
                death_by_type = list(zip(read_column(output, "cell_type"), read_column(output, "dead")))
                assert death_by_type.count((1.0, 1.0)) == 16
                assert death_by_type.count((2.0, 0.0)) == 16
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
        config = read_model(filename)
        config["save"]["full_data"]["enable"] = "false"
        write_model(config, filename)
        command = [str(ROOT / "project_gpu"), str(filename)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
        assert re.search(r"Simulated [\d.]+ min with 64 cells", result.stdout), result.stdout

        for invalid in (["0"], ["-1"], ["48x"], ["4294967296"], ["64", "--capacity", "65"]):
            result = subprocess.run([*command, "--capacity", *invalid], cwd=ROOT, capture_output=True, text=True)
            assert result.returncode and "Usage:" in result.stderr, result
        result = subprocess.run([*command, "--capacity", "48"], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode != 0 and "slot or spring degree capacity exhausted" in result.stderr, result


def compare_repeated_runs(executable):
    with tempfile.TemporaryDirectory(prefix="physicell-repeated-") as temporary:
        root = Path(temporary)
        first_model, _ = configure(root, "seed-v2")

        second = read_model(ROOT / "tests/fixtures/growing/model.yaml")
        second["options"]["random_seed"] = "41"
        second["initial_conditions"]["cell_positions"]["folder"] = str(root)
        second["initial_conditions"]["cell_positions"]["filename"] = "spheroid.csv"
        (root / "spheroid.csv").write_text(
            "x,y,z,type,nutrient secretion,migration speed\n"
            "16,0,0,spheroid,0.52,0.25\n"
        )
        second_model = root / "spheroid.yaml"
        write_model(second, second_model)
        models = (first_model, second_model)

        # The integer seed in user_parameters takes precedence over options.
        override = read_model(second_model)
        override["options"]["random_seed"] = "17"
        override["user_parameters"].update({
            "random_seed": {"type": "int", "value": "41"},
            "record_label": {"type": "string", "value": "spheroid"},
            "trace": {"type": "bool", "value": "false"},
            "weight": {"type": "double", "value": "0.125"},
        })
        override_model = root / "override.yaml"
        write_model(override, override_model)
        override["user_parameters"]["trace"]["value"] = "sometimes"
        malformed = root / "malformed-parameter.yaml"
        write_model(override, malformed)
        result = subprocess.run([str(ROOT / "project_gpu"), str(malformed)], cwd=ROOT,
                                capture_output=True, text=True)
        assert result.returncode == 1 and "expected true or false" in result.stderr, result

        second["initial_conditions"]["cell_positions"]["filename"] = "invalid-number.csv"
        (root / "invalid-number.csv").write_text("x,y,z,type\nnope,0,0,spheroid\n")
        invalid_cells = root / "invalid-number.yaml"
        write_model(second, invalid_cells)
        result = subprocess.run([str(ROOT / "project_gpu"), str(invalid_cells)], cwd=ROOT,
                                capture_output=True, text=True)
        assert result.returncode == 1 and "Invalid initial cell CSV number" in result.stderr, result

        invalid_v1, _ = configure(root, "seed-v1")
        (root / "seed-v1.csv").write_text("1,2,3,1e\n")
        result = subprocess.run([str(ROOT / "project_gpu"), str(invalid_v1)], cwd=ROOT,
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == 1 and "Invalid numeric value" in result.stderr, result

        mat_model, _ = configure(root, "field-matlab-truncated")
        mat_file = root / "field-matlab-truncated.mat"
        mat_file.write_bytes(mat_file.read_bytes()[:-1])
        truncated = subprocess.run([str(ROOT / "project_gpu"), str(mat_model)], cwd=ROOT,
                                   capture_output=True, text=True)
        assert truncated.returncode == 1 and "Truncated MATLAB" in truncated.stderr, (
            truncated.stdout + truncated.stderr
        )

        bad_model = read_model(first_model)
        ruleset = bad_model["cell_rules"][0]
        ruleset.update(enabled="true", folder=str(root), filename="broken.csv")
        bad_model_path = root / "broken.yaml"
        write_model(bad_model, bad_model_path)
        for expected, contents in (
            ("Cannot open cell rules file", None),
            ("broken.csv:1:", "tumor,cytokine,increases,apoptosis,nope,1,1,0\n"),
            ("broken.csv:2: Duplicate signal", "tumor,cytokine,increases,apoptosis,1,0.5,1,0\n" * 2),
            ("broken.csv:1: Unknown signal", "tumor,absent,decreases,apoptosis,0,0.5,1,0\n"),
        ):
            if contents is not None:
                (root / "broken.csv").write_text(contents)
            result = subprocess.run([str(ROOT / "project_gpu"), str(bad_model_path)], cwd=ROOT,
                                    capture_output=True, text=True)
            assert result.returncode == 1 and expected in result.stderr, result.stdout + result.stderr

        def run_cases(*cases, recover=False):
            command = [str(executable)]
            if recover:
                command.append("--recover")
            for model, output in cases:
                command.extend((str(model), str(output)))
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr

        def payloads(directory):
            files = {path.name: path.read_bytes() for path in directory.iterdir()
                     if path.suffix in {".json", ".mat", ".txt", ".bin"} and path.name != "run.json"}
            assert {"initial.json", "final.json", "initial_cells.mat", "final_cells.mat"} <= files.keys()
            return files

        fresh = [root / f"fresh-{i}" for i in range(len(models))]
        for model, output in zip(models, fresh):
            run_cases((model, output))
        overridden = root / "overridden"
        run_cases((override_model, overridden))
        assert payloads(overridden) == payloads(fresh[1]), "Legacy seed override changed the trajectory"
        for pair in ((0, 1), (1, 0)):
            repeated = [root / f"repeated-{pair[0]}-{i}" for i in pair]
            run_cases(*[(models[i], output) for i, output in zip(pair, repeated)])
            for i, output in zip(pair, repeated):
                assert payloads(fresh[i]) == payloads(output), (pair, models[i])
        recovered = root / "recovered"
        run_cases((bad_model_path, root / "rejected"), (second_model, recovered), recover=True)
        assert payloads(fresh[1]) == payloads(recovered)
        print("Two different CUDA models match fresh-process snapshots in both orders and after a parse error")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-linked-reference"]:
        linked_reference()
    elif sys.argv[1:] == ["--compare-linked"]:
        compare_linked(linked_reference())
    elif len(sys.argv) == 3 and sys.argv[1] == "--compare-repeated":
        compare_repeated_runs(Path(sys.argv[2]).resolve(strict=True))
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit(f"Unknown arguments: {sys.argv[1:]}")
