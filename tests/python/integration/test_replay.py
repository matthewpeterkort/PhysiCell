"""Check an independent reference binary and repeated runs in the same process."""

import hashlib
import math
import struct
import subprocess

import pytest
from resident_cases import (
    ROOT,
    configure,
    contact_sets,
    linked_reference,
    load_mat,
    read_manifest,
    read_model,
    run_model,
    write_model,
)

pytestmark = pytest.mark.gpu


def test_linked_parity(tmp_path, pytestconfig):
    if not pytestconfig.getoption("--check-linked"):
        pytest.skip("Set --check-linked with a pinned reference binary")
    reference = linked_reference()
    candidate = ROOT / "project_gpu"
    candidate_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert candidate_hash != hashlib.sha256(reference.read_bytes()).hexdigest(), (
        "The two binaries are identical"
    )
    print(f"Candidate SHA-256 {candidate_hash}", flush=True)
    scratch = tmp_path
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
    manifests = sorted(path.stem for path in new.glob("*.json") if path.name != "run.json")
    assert "initial" in manifests and "final" in manifests
    assert manifests == sorted(path.stem for path in old.glob("*.json"))
    for name in manifests:
        manifest = read_manifest(new, name)
        reference = read_manifest(old, name)
        width, count, matrix = load_mat(new / manifest["cells"]["file"])
        if "exact_ids" not in reference["cells"]:
            # Older manifests have only the FP64 column. This fixture uses small, exact IDs.
            identity = manifest["cells"].pop("exact_ids")
            ids = (new / identity["ID"]["file"]).read_bytes()
            assert struct.unpack(f"<{count}Q", ids) == matrix[::width]
        assert manifest == reference, name
        assert (manifest["cells"]["width"], manifest["cells"]["count"]) == (width, count)
        for filename in (manifest["mesh"]["file"], manifest["fields"]["file"], *manifest["graphs"].values()):
            assert (new / filename).is_file(), filename
    position = next(
        column["index"]
        for column in read_manifest(new, "initial")["cells"]["columns"]
        if column["name"] == "position"
    )
    width, _, initial = load_mat(new / "initial_cells.mat")
    _, _, final = load_mat(new / "final_cells.mat")
    assert any(
        math.floor(x / 30) != math.floor(y / 30)
        for x, y in zip(initial[position::width], final[position::width])
    ), "No x voxel crossing"
    mat_files = sorted(path.name for path in old.glob("*.mat"))
    assert mat_files == sorted(path.name for path in new.glob("*.mat"))
    for name in mat_files:
        left, right = load_mat(old / name), load_mat(new / name)
        assert left[:2] == right[:2], name
        assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) for a, b in zip(left[2], right[2])), name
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
        assert (reference_directory / filename).read_bytes() == (
            candidate_directory / filename
        ).read_bytes(), filename


def test_repeated_runs(tmp_path, pytestconfig):
    executable = ROOT / pytestconfig.getoption("--build-dir") / "test_repeated_runs_gpu"
    root = tmp_path
    first_model, _ = configure(root, "seed-v2")

    second = read_model(ROOT / "tests/fixtures/growing/model.yaml")
    second["options"]["random_seed"] = "41"
    second["initial_conditions"]["cell_positions"]["folder"] = str(root)
    second["initial_conditions"]["cell_positions"]["filename"] = "spheroid.csv"
    (root / "spheroid.csv").write_text(
        "x,y,z,type,nutrient secretion,migration speed\n16,0,0,spheroid,0.52,0.25\n"
    )
    second_model = root / "spheroid.yaml"
    write_model(second, second_model)
    models = (first_model, second_model)

    # The integer seed in user_parameters takes precedence over options.
    override = read_model(second_model)
    override["options"]["random_seed"] = "17"
    override["user_parameters"].update(
        {
            "random_seed": {"type": "int", "value": "41"},
            "record_label": {"type": "string", "value": "spheroid"},
            "trace": {"type": "bool", "value": "false"},
            "weight": {"type": "double", "value": "0.125"},
        }
    )
    override_model = root / "override.yaml"
    write_model(override, override_model)
    override["user_parameters"]["trace"]["value"] = "sometimes"
    malformed = root / "malformed-parameter.yaml"
    write_model(override, malformed)
    result = subprocess.run(
        [str(ROOT / "project_gpu"), str(malformed)], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 1 and "expected true or false" in result.stderr, result

    second["initial_conditions"]["cell_positions"]["filename"] = "invalid-number.csv"
    (root / "invalid-number.csv").write_text("x,y,z,type\nnope,0,0,spheroid\n")
    invalid_cells = root / "invalid-number.yaml"
    write_model(second, invalid_cells)
    result = subprocess.run(
        [str(ROOT / "project_gpu"), str(invalid_cells)], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 1 and "Invalid initial cell CSV number" in result.stderr, result

    invalid_v1, _ = configure(root, "seed-v1")
    (root / "seed-v1.csv").write_text("1,2,3,1e\n")
    result = subprocess.run(
        [str(ROOT / "project_gpu"), str(invalid_v1)], cwd=ROOT, capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 1 and "Invalid numeric value" in result.stderr, result

    mat_model, _ = configure(root, "field-matlab-truncated")
    mat_file = root / "field-matlab-truncated.mat"
    mat_file.write_bytes(mat_file.read_bytes()[:-1])
    truncated = subprocess.run(
        [str(ROOT / "project_gpu"), str(mat_model)], cwd=ROOT, capture_output=True, text=True
    )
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
        result = subprocess.run(
            [str(ROOT / "project_gpu"), str(bad_model_path)], cwd=ROOT, capture_output=True, text=True
        )
        assert result.returncode == 1 and expected in result.stderr, result.stdout + result.stderr

    def run_cases(*cases, recover=False):
        command = [str(executable)]
        if recover:
            command.append("--recover")
        for model, output in cases:
            command.extend((str(model), str(output)))
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    def payloads(*directories):
        files = {}
        for directory in directories:
            for path in directory.iterdir():
                if path.suffix not in {".json", ".mat", ".txt", ".bin"} or path.name == "run.json":
                    continue
                data = path.read_bytes()
                if path.name in files:
                    assert path.name == "initial_mesh0.mat" and files[path.name] == data
                files[path.name] = data
        assert {"initial.json", "final.json", "initial_cells.mat", "final_cells.mat"} <= files.keys()
        return files

    fresh = [root / f"fresh-{i}" for i in range(len(models))]
    for model, output in zip(models, fresh):
        run_cases((model, output))
    stepped = root / "stepped"
    subprocess.run([executable, "--step", second_model, stepped], cwd=ROOT, check=True, timeout=60)
    assert payloads(stepped) == payloads(fresh[1]), "Stepping split changed the trajectory or snapshot cadence"
    paused, resumed = root / "paused", root / "resumed"
    subprocess.run([executable, "--pause", second_model, paused], cwd=ROOT, check=True, timeout=60)
    assert (paused / "output00000002.json").is_file()
    assert not (paused / "output00000003.json").exists()
    assert not (paused / "final.json").exists()
    initial_time = (paused / "initial.json").stat().st_mtime_ns
    subprocess.run(
        [
            ROOT / "project_gpu", second_model, "--run-dir", resumed, "--snapshots", "on",
            "--resume", paused / "state.pc",
        ],
        cwd=ROOT,
        check=True,
        timeout=60,
    )
    assert (paused / "initial.json").stat().st_mtime_ns == initial_time
    assert payloads(paused, resumed) == payloads(fresh[1]), "Restart changed snapshot bytes or schedule"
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
