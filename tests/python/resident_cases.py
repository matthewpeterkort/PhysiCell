"""Input generation, execution and snapshot access shared by the CUDA tests."""

import hashlib
import json
import math
import os
import re
import struct
import subprocess
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import yaml
from physicell import Snapshot
from physicell._generated._contract import PROFILE_BLOCKS

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "examples/tumor_immune/model.yaml"


def read_model(filename):
    model = yaml.load(filename.read_text(), Loader=yaml.BaseLoader)
    # Give variant builders independent copies of profile blocks they edit.
    if profiles := model.get("cell_profiles"):
        for cell in model["cells"].values():
            if profile_name := cell.get("profile"):
                profile = profiles[profile_name]
                for table, field in PROFILE_BLOCKS:
                    if table == "CellTraits" and field in profile and field not in cell:
                        cell[field] = deepcopy(profile[field])
    # Tests commonly copy this model into a temporary directory.
    root = filename.absolute().parent
    initial = model.get("initial", {})
    if initial.get("filename"):
        initial["filename"] = str(root / initial["filename"])
    for rule_file in model.get("rule_files", ()):
        if rule_file.get("filename"):
            rule_file["filename"] = str(root / rule_file["filename"])
    return model


def write_model(model, filename):
    filename.write_text(yaml.safe_dump(model, sort_keys=False))


def named(items, name, *, field="name"):
    if isinstance(items, Mapping):
        return items[name]
    return next(item for item in items if item[field] == name)


def configure(directory, case):
    config = read_model(SOURCE)
    definitions = config["cells"]
    output = directory / (case + "-gpu")
    config["save"]["folder"] = str(output)
    config["save"]["full_data"]["enabled"] = "true"
    tumor = named(config["cells"], "tumor")
    for index, definition in enumerate(definitions.values()):
        phenotype = definition
        phenotype["motility"]["enabled"] = "false"
        phenotype["cycle"]["transitions"][0]["rate"] = "0"
        for model in phenotype["death"]:
            model["rate"] = "0"
        if case in ("division", "asymmetric", "fusion", "ingest"):
            definition["custom_data"]["sample"] = {
                "conserved": True,
                "value": int(definition.get("id", index)) + 1,
            }
    if case != "parity":
        config["rule_files"][0]["enabled"] = "false"
        config["overall"]["max_time"] = "0"
    if case in ("division", "asymmetric"):
        tumor["cycle"]["transitions"][0]["rate"] = "1"
    if case == "asymmetric":
        tumor["cycle"]["asymmetric_division"] = {"enabled": True, "probabilities": {"t_cell": 1}}
        for definition in tuple(definitions.values())[1:]:
            definition["cycle"]["asymmetric_division"] = {"enabled": True, "probabilities": {}}
    if case in ("death", "removal"):
        model = named(tumor["death"], "apoptosis", field="model")
        model["rate"] = "1"
        if case == "removal":
            config["overall"]["dt_phenotype"] = "0.1"
            config["overall"]["max_time"] = "0.25"
            model["rate"] = "100"
            # The reference shares the apoptosis phase model across cell types.
            for definition in definitions.values():
                apoptosis = named(definition["death"], "apoptosis", field="model")
                apoptosis.pop("transitions", None)
                apoptosis["durations"] = [{"phase": "0", "fixed_duration": "true", "duration": "0.05"}]
    if case == "death-template-isolation":
        config["overall"]["dt_phenotype"] = "0.1"
        config["overall"]["max_time"] = "0.25"
        for cell_type, duration in (("tumor", "0.05"), ("t_cell", "10")):
            definition = named(definitions, cell_type)
            death = named(definition["death"], "apoptosis", field="model")
            death["rate"] = "100"
            death.pop("transitions", None)
            death["durations"] = [{"phase": "0", "fixed_duration": "true", "duration": duration}]
    if case in ("fusion", "ingest", "attack", "ingest-chain"):
        relationship = {"fusion": "fusion", "ingest": "live_phagocytosis",
                        "attack": "attack", "ingest-chain": "live_phagocytosis"}[case]
        # Keep descendants' incoming rates at zero for a tumor-only change.
        inherited = tumor["interactions"]
        for definition in definitions.values():
            definition["interactions"] = {**inherited, **definition.get("interactions", {}), relationship: {}}
        tumor["interactions"][relationship]["t_cell"] = 100
    if case in ("springs", "attack"):
        config["overall"]["max_time"] = "0.11"
    if case == "springs":
        config["options"]["automated_spring_adhesions"] = True
        for definition in definitions.values():
            mechanics = definition.setdefault("mechanics", {})
            mechanics["attachment_rate"] = "100"
            mechanics["detachment_rate"] = "100"
            mechanics["maximum_number_of_attachments"] = "2"
    if case == "attack":
        interactions = tumor["interactions"]
        interactions["attack_damage_rate"] = "2"
        interactions["attack_duration"] = "100"
    if case == "transformation":
        tumor["transformations"] = {"t_cell": 10}
        for definition in tuple(definitions.values())[1:]:
            definition["transformations"] = {}
        tumor["volume"]["fluid_change_rate"] = "0.123"
        named(config["cells"], "t_cell")["volume"]["fluid_change_rate"] = "0.456"
        named(config["cells"], "macrophage")["volume"]["fluid_change_rate"] = "0.05"
    if case == "necrosis":
        config["overall"]["dt_phenotype"] = "0.1"
        config["overall"]["max_time"] = "0.25"
        model = named(tumor["death"], "necrosis", field="model")
        model["rate"] = "100"
        model["parameters"]["relative_rupture_volume"] = "1.01"
        model["parameters"]["unlysed_fluid_change_rate"] = "10"
        model["parameters"]["lysed_fluid_change_rate"] = "0.08"
        for definition in tuple(definitions.values())[1:]:
            necrosis = named(definition["death"], "necrosis", field="model")
            necrosis["parameters"]["relative_rupture_volume"] = 2
    if case in ("seed-v1", "seed-v2"):
        config["initial"]["random_per_type"] = "2"
        positions = config["initial"]
        positions["filename"] = str(directory / (case + ".csv"))
        if case == "seed-v1":
            (directory / (case + ".csv")).write_text("1,2,3,0\n4,5,6,1\n")
        else:
            (directory / (case + ".csv")).write_text(
                "x,y,z,type,volume,custom:sample,migration speed,anti_tumoral_factor secretion,apoptosis\n"
                "1,2,3,tumor,skip,8,0.31,3.125,0.0007\n"
                "4,5,6,t_cell,3000,,0.41,skip,skip\n"
            )
            definition = named(config["cells"], "tumor")
            definition["distributions"] = [
                {"type": "uniform", "check_base": "false", "behavior": "volume", "min": "2800", "max": "2900"}
            ]
    if case == "ingest-chain":
        t_cell = named(config["cells"], "t_cell")
        t_cell["interactions"]["live_phagocytosis"] = {"macrophage": 100, "t_cell": 0}
        positions = config["initial"]
        positions["filename"] = str(directory / ("ingest-chain.csv"))
        (directory / "ingest-chain.csv").write_text(
            "x,y,z,type\n28,28,0,tumor\n28.1,28,0,t_cell\n28.2,28,0,macrophage\n"
        )
    if case == "generated":
        config["initial"]["enabled"] = "false"
        config["initial"]["random_per_type"] = "64"
        for index, variable in enumerate(config["substrates"].values()):
            variable["initial_condition"] = str((index + 1) / 8)
        for axis in "xyz":
            config["domain"][axis][0] = "0"
            config["domain"][axis][1] = "8"
    if case in ("compact-bins", "wide-contacts"):
        for axis, extent in zip("xyz", (150, 90, 90)):
            config["domain"][axis][0] = "0"
            config["domain"][axis][1] = str(extent)
        config["domain"]["spacing"] = "30"
        positions = config["initial"]
        positions["filename"] = str(directory / (case + ".csv"))
        if case == "wide-contacts":
            tumor["volume"]["total"] = str(4 * math.pi * 20**3 / 3)
            rows = "29,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        else:
            rows = "59,44,44,tumor\n61,44,44,tumor\n135,75,75,tumor\n"
        (directory / (case + ".csv")).write_text("x,y,z,type\n" + rows)
    if case in ("transport-order", "transport-shared"):
        for axis, extent in zip("xyz", (2, 1, 1)):
            config["domain"][axis][0] = "0"
            config["domain"][axis][1] = str(extent)
        config["domain"]["spacing"] = "1"
        positions = config["initial"]
        positions["filename"] = str(directory / (case + ".csv"))
        rows = "x,y,z,type\n0.5,0.5,0.5,tumor\n"
        tumor["volume"]["total"] = "1"
        tumor["volume"]["nuclear"] = "0.3"
        variable = config["substrates"]["anti_tumoral_factor"]
        variable["diffusion_coefficient"] = "100"
        variable["decay_rate"] = "0"
        rates = tumor["secretion"]["anti_tumoral_factor"]
        rates["rate"] = "100"
        rates["target"] = "2"
        if case == "transport-shared":
            rows += "0.6,0.5,0.5,t_cell\n"
            t_cell = named(definitions, "t_cell")
            t_cell["volume"].update(total="1", nuclear="0.3")
            rates = t_cell["secretion"]["anti_tumoral_factor"]
            rates.update(rate="100", target="0", uptake="0")
        (directory / positions["filename"]).write_text(rows)
    if case.startswith("field-"):
        config["initial"]["enabled"] = "false"
        for axis in "xyz":
            config["domain"][axis][0] = "0"
            config["domain"][axis][1] = "3"
        for variable in config["substrates"].values():
            variable.update(diffusion_coefficient="0", decay_rate="0")
        field = config.setdefault("field_options", {}).setdefault("initial_condition", {})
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
            substrates = list(config["substrates"])
            unlabeled = case == "field-csv-unlabeled"
            header = "" if unlabeled else ",".join(["x", "y", "z", *substrates]) + "\n"
            contents = header + "".join(",".join(map(str, row)) + "\n" for row in rows)
            source.write_bytes((contents.replace("\n", "\r\n") if unlabeled else contents).encode())
    if case == "empty":
        config["initial"]["enabled"] = "false"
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
