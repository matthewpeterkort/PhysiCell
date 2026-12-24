"""Input generation, execution and snapshot access shared by the CUDA tests."""

import hashlib
import json
import math
import os
import re
import struct
import subprocess
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml
from physicell import Snapshot
from physicell.composition.sources import input_location

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "examples/tumor_immune/model.yaml"


def read_model(filename):
    path, record = input_location(filename)
    if record is not None:
        return deepcopy(_records(path)[record])
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


@lru_cache(maxsize=1)
def _records(path):
    return yaml.load(path.read_bytes(), Loader=yaml.BaseLoader)["records"]


def write_model(model, filename):
    filename.write_text(yaml.safe_dump(model, sort_keys=False))


def named(items, name):
    return next(item for item in items if item["name"] == name)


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
                "x,y,z,type,volume,custom:sample,migration speed,anti_tumoral_factor secretion,apoptosis\n"
                "1,2,3,tumor,skip,8,0.31,3.125,0.0007\n"
                "4,5,6,t_cell,3000,,0.41,skip,skip\n"
            )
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
            "x,y,z,type\n28,28,0,tumor\n28.1,28,0,t_cell\n28.2,28,0,macrophage\n"
        )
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
        rows = [
            (x + 0.5, y + 0.5, z + 0.5, *(x + 3 * y + 9 * z + s / 8 for s in range(5)))
            for z in range(3)
            for y in range(3)
            for x in range(3)
        ]
        if case.endswith("-duplicate"):
            rows[-1] = rows[0]
        if case.endswith("-outside"):
            rows[-1] = (4.0, *rows[-1][1:])
        if case.endswith("-nonfinite"):
            rows[-1] = (*rows[-1][:-1], math.nan)
        if matlab:
            name = b"initial\0"
            source.write_bytes(
                struct.pack("<5i", 0, len(rows), 8, 0, len(name))
                + name
                + b"".join(struct.pack(f"<{len(rows)}d", *column) for column in zip(*rows))
            )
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
        if kind not in (0, 10) or imaginary:
            raise ValueError(f"Unexpected MAT format in {path}")
        stream.read(name_length)
        scalar = "f" if kind == 10 else "d"
        itemsize = 4 if kind == 10 else 8
        data = stream.read()
        if len(data) != fields * cells * itemsize:
            raise ValueError(f"Invalid MAT size in {path}")
        return fields, cells, struct.unpack(f"<{fields * cells}{scalar}", data)


def read_manifest(output, snapshot):
    manifest = json.loads((output / (snapshot + ".json")).read_text(encoding="utf-8"))
    assert manifest["schema_version"] in (1, 2, 3, 4, 5)
    return manifest


def read_column(output, key, *, snapshot="final"):
    values = Snapshot(output / (snapshot + ".json")).cell_column(key)
    if values.ndim == 2:
        values = values[:, 0]
    return tuple(values.tolist())


def launch(executable, model, *arguments, env=None, memcheck=False, timeout=None):
    command = [executable, model, *arguments]
    if memcheck:
        command = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "91", *command]
    completed = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout
    )
    if memcheck:
        assert "ERROR SUMMARY: 0 errors" in completed.stderr + completed.stdout, completed.stderr
    return completed


def run_model(executable, filename):
    env = dict(os.environ, BIOFVM_REPORT_TRANSFERS="1")
    options = ["--snapshot-format", "legacy"]
    current = executable == ROOT / "project_gpu"
    if current:
        output = ROOT / read_model(filename).get("save", {}).get("folder", "output")
        options.extend(("--run-dir", output))
    completed = launch(executable, filename, *options, env=env)
    # A pinned build predating format selection already writes full matrices.
    if (
        completed.returncode
        and not current
        and completed.stderr.startswith("Usage:")
        and "--snapshot-format" not in completed.stderr
    ):
        completed = launch(executable, filename, env=env)
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    if current:
        return json.loads((output / "run.json").read_text(encoding="utf-8"))["cell_count"]
    count = re.search(r"Simulated .* with (\d+) cells", completed.stdout)
    if not count:
        raise AssertionError(completed.stdout)
    return int(count[1])


def run(directory, case):
    filename, output = configure(directory, case)
    return run_model(ROOT / "project_gpu", filename), output


def contact_sets(path):
    return {
        int(row): {int(target) for target in targets.strip().split(",") if target}
        for row, _, targets in (line.partition(":") for line in path.read_text().splitlines())
    }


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
