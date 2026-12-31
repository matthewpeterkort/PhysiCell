"""Sandbox IO for structured studies. Never import or execute worker code on the host."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from study_protocol import control_conditions, digest, grid, label, number, require, text

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path.cwd()


def ledger():
    return runpy.run_path(str(ROOT / "decision_evidence.py"))


def content(name, suffixes):
    api = ledger()
    path, target = api["source_path"](name)
    require(path.suffix in suffixes, f"Unexpected file type for {name}")
    return api["read_artifact"](target)


def read_json(name):
    obj = json.loads(content(name, {".json"}))
    require(isinstance(obj, dict), "Expected a JSON object")
    return obj


def store(name, data):
    path = ROOT / name
    require(path.parent == ROOT and not path.is_symlink(), "Unsafe study output")
    with tempfile.NamedTemporaryFile(mode="wb", dir=ROOT, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return "research/" + name


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(owner, files, status="study", **fields):
    api = ledger()
    hashes = {name: sha(api["read_artifact"](api["source_path"](name)[1])) for name in files}
    result = api["record"](dict(id=owner, status=status, artifacts=hashes, **fields))
    require(result.get("entry"), "Archive write failed")
    return result["entry"]


def inventory(action):
    path = action["args"]["path"]
    doc = read_json(path)
    sources = {}
    for key, point in doc["points"].items():
        source = point["document"]
        require(source.startswith("research/") and source != path, "Cite a separate source record")
        if source not in sources:
            data = content(source, {".txt", ".md", ".csv", ".tsv"})
            sources[source] = data.decode()
        quote = point["excerpt"]
        require(text(quote, 1500) and quote in sources[source], f"Missing excerpt for {key}")
        point["document_hash"] = sha(sources[source].encode())
        point["source_hash"] = digest([point["document_hash"],point["locator"],quote])
        if point.get("role") == "paper":
            import re
            from decimal import Decimal
            tokens = re.findall(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", quote)
            require(any(Decimal(t)==Decimal(str(point["target"])) for t in tokens),
                    f"No matching literal in source for {key}. Use derived with the conversion.")
        require(point.get("role") != "derived" or text(point.get("derivation")), "Missing derivation")
    # Keep only the citation map and submitted inventory in the bundle, never the full paper.
    entry = archive(action["action"], [path], status="inventory")
    return dict(source=doc["source"], points=doc["points"], entry=entry)


def lookup(model, key):
    parent = model
    for token in key.split(".")[:-1]:
        parent = parent[int(token)] if isinstance(parent, list) else parent[token]
    last = key.split(".")[-1]
    leaf = int(last) if isinstance(parent, list) else last
    require(isinstance(parent[leaf], (str, int, float, bool)), f"Expected a scalar at {key}")
    return parent, leaf


def materialize(point, template, setting):
    """Operate only on existing leaves and pin every seed and condition."""
    generated = []
    for seed in point["seeds"]:
        model = deepcopy(template)
        for path, value in {**setting, **dict.fromkeys(point["seed_paths"], seed)}.items():
            parent, leaf = lookup(model, path)
            require(number(parent[leaf]), f"Expected a numeric setting at {path}")
            parent[leaf] = value
        for path, expected in point["conditions"].items():
            parent, leaf = lookup(model, path)
            actual = parent[leaf]
            require(actual == expected and (number(actual) and number(expected) or type(actual) is type(expected)),
                    f"Condition {path} is {actual!r}, expected {expected!r}")
        require(not (model.get("options") or {}).get("clock_seed"), "Require fixed seeds")
        generated.append(model)
    return generated


def fixture_test(script, fixture, expected):
    require(isinstance(expected, dict) and number(expected.get("value")), "Provide known fixture output")
    fixture_path = ledger()["source_path"](fixture)[1]
    data = content(fixture, {".json"})
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        (Path(folder) / "fixture.json").write_bytes(data)
        output = subprocess.run([sys.executable, str(script), folder, "fixture"], capture_output=True,
                                timeout=60, check=True)
    result = json.loads(output.stdout)
    require(result == expected and fixture_path.is_file(), "Analyzer failed its supplied fixture")


def git(*args, data=None):
    return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args],
                                   cwd=WORKSPACE, input=data, timeout=60)


def checkout():
    runner = runpy.run_path(str(ROOT / "run-verified-cuda.py"))
    return dict(head=git("rev-parse","HEAD").decode().strip(),
                index=sha(git("ls-files","--stage","-z")),
                commit=runner["candidate_snapshot"](WORKSPACE),
                engine=runner["engine_source"](WORKSPACE))


def check_base(base, current):
    require(base["head"] == current["head"] and base["index"] == current["index"],
            "HEAD or index changed during trial. Preserve both versions for review.")


def settle(request):
    """Apply only the inverse of the captured trial. A redelivery after restore is a no-op."""
    base = request["base"]
    current = checkout()
    check_base(base,current)
    candidate = request["candidate"]
    if not request["keep"] and current == base:
        return current
    require(current == candidate, "Checkout changed after capture. Preserve edits for review.")
    if request["keep"]:
        return current
    patch = git("diff","--no-ext-diff","--no-textconv","--no-renames","--binary",
                "--src-prefix=a/","--dst-prefix=b/",candidate["commit"],base["commit"],"--")
    require(patch, "Unarchived engine edits. Refusing an incomplete restore.")
    git("apply","--check","--whitespace=nowarn","-",data=patch)
    git("apply","--whitespace=nowarn","-",data=patch)
    restored = checkout()
    require(restored == base, "Restored source differs from checkpoint")
    return restored


def prepare(request):
    import yaml
    action, point = request["reply"], request["protocol"]
    name = action["args"]["path"]
    plan = read_json(name)
    overrides=plan.get("control_overrides",{})
    point=dict(point,conditions=control_conditions(point,request.get("kind"),overrides))
    path = plan["template"]
    require(path.startswith("research/") and Path(path).parent == Path("research"),
            "Use a standalone template in research/ so all records resolve the same external files")
    template = yaml.safe_load(content(path, {".yaml", ".yml"}))
    require(isinstance(template, dict) and "records" not in template, "Supply one selected YAML model")
    require(number(plan.get("output_gib")) and plan["output_gib"] > 0, "Specify total output_gib per setting")
    require(type(plan.get("seconds")) is int and 0 < plan["seconds"] <= 86400, "Estimate seconds per setting")
    require(isinstance(plan["analyzers"], list) and 1 <= len(plan["analyzers"]) <= 4,
            "Specify one to four analyzers")
    analyzers = []
    for spec in plan["analyzers"]:
        script = ledger()["source_path"](spec["script"])[1]
        before = sha(content(spec["script"], {".py"}))
        fixture_test(script, spec["fixture"], spec["expected"])
        require(before == sha(script.read_bytes()), "Analyzer changed during fixture")
        entry = archive(action["action"], [spec["script"], spec["fixture"]], status="estimator")
        analyzers.append(dict(script=spec["script"], digest=before, entry=entry))
        if "point" in spec:
            require(label(spec["point"]), "Invalid secondary point ID")
            analyzers[-1]["point"]=spec["point"]
    runner = runpy.run_path(str(ROOT / "run-verified-cuda.py"))
    engine = runner["engine_source"](WORKSPACE)
    require(engine, "Missing engine source")
    captured = None
    if request.get("kind") == "engine":
        base = request["base"]
        captured = checkout()
        check_base(base,captured)
        paths = git("diff","--no-renames","--name-only","-z",base["commit"],captured["commit"],"--")
        require(engine == captured["engine"] and engine != base["engine"], "Expected a new engine")
        require(any(p.startswith(b"tests/cpp/") for p in paths.split(b"\0")),
                "Include a C++ regression test in this candidate")
        changes = git("diff","--no-renames","--name-only","-z","HEAD","--")
        changes += git("ls-files","--others","--exclude-standard","-z")
        allowed = (b"src/core/",b"src/schema/",b"src/generated/cpp/",b"src/python/physicell/_generated/",
                   b"tests/cpp/",b"tests/fixtures/schema/")
        require(all(not p or p==b"Makefile" or p.startswith(allowed) for p in changes.split(b"\0")),
                "Limit candidate edits to captured engine, schema, bindings, C++ tests and Makefile")
    settings = grid(point, plan.get("axes", {}))
    generated = []
    for setting in settings:
        inputs = []
        for model in materialize(point, template, setting):
            data = json.dumps(model, sort_keys=True, allow_nan=False).encode()
            config = store("study-" + sha(data) + ".yaml", data)
            files = runner["yaml_inputs"](ROOT / Path(config).name, "")
            require(all(f.is_relative_to(ROOT) or f.is_relative_to(WORKSPACE) for f in files),
                    "External file outside the project")
            external = {str(f): runner["file_sha256"](f) for f in sorted(files)}
            inputs.append(dict(config=config, sha256=sha(data), external=external))
        generated.append(dict(setting=setting, inputs=inputs))
    entry = archive(action["action"], [name, path], status="design")
    return dict(engine=engine, entry=entry, analyzers=analyzers, settings=generated,control_overrides=overrides,
                candidate=captured and captured["commit"], checkout=captured,
                release=plan.get("release_after_reduction") is True,
                seconds=plan["seconds"], output_gib=plan["output_gib"])


def outcome(request):
    batch = request["batch"]
    result = read_json("research/" + batch["path"])
    api = ledger()
    verified = api["batch_fact"](batch["path"], archive=True)
    require(verified == batch, "Receipt changed after submission")
    rows = []
    for i, attempt in enumerate(result["attempts"]):
        run = read_json("research/" + attempt["record"])
        analysis = read_json("research/" + attempt["analysis"]["path"])
        data = run.get("experiment_inputs", {})
        config = (data.get("arguments") or [""])[0]
        inputs = dict(data.get("files", {}))
        rows.append(dict(status=run.get("status"), engine=run.get("engine_source"),
                         binary=run.get("binary_sha256"), work_id=run["work_id"],
                         candidate=run.get("candidate_commit"), checked=run.get("gpu_tests_passed", 0),
                         config=inputs.pop(config, None), external=inputs,
                         analyzer=attempt["analysis"]["script_sha256"], result=analysis,
                         record="research/" + attempt["record"], run_id=verified["runs"][i]["run"]))
    return dict(rows=rows, entry=verified["evidence_entry"])


def snapshot(request):
    payload = request["record"]
    data = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    name = store("result-" + sha(data) + ".json", data)
    fields = dict(batch_receipt=payload["receipt"], benchmark=payload["point"])
    if payload.get("candidate") and payload["checked"] and (payload.get("trial") or {}).get("kind")=="engine":
        run = payload["primary_run"]
        fields["engine_trial"] = dict(candidate_commit=payload["candidate"], run=run)
        fields["comparison"] = dict(run=run, error=payload["error"], outcome=payload["outcome"])
    entry = archive(payload["owner"], [name], status="decide", **fields)
    return dict(id=payload["owner"], receipt=payload["receipt"], analysis=Path(name).name,
                evidence_entry=entry, sha256=sha(data))


def handle(request):
    op = request["operation"]
    if op == "checkpoint":
        return checkout()
    if op == "settle":
        return settle(request)
    if op == "reply":
        token = request["action"]
        require(label(token), "Invalid action ID")
        path = f"research/reply-{token}.json"
        if not (ROOT / Path(path).name).is_file():
            return {}
        return read_json(path)
    if op == "inventory":
        return inventory(request["reply"])
    if op == "design_question":
        plan = read_json(request["reply"]["args"]["path"])
        return {key: plan[key] for key in ("point", "test") if key in plan}
    if op == "turn_receipt":
        run = request["run"]
        require(isinstance(run, str) and len(run) <= 100 and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in run)
                and run, "Invalid completed run ID")
        path = f"research/turn-{run}.json"
        if not (ROOT / Path(path).name).is_file():
            return {}
        return read_json(path)
    if op == "prepare":
        return prepare(request)
    if op == "outcome":
        return outcome(request)
    if op == "snapshot":
        return snapshot(request)
    if op == "finding":
        action = request["reply"]
        evidence = action["args"]["evidence"]
        require(isinstance(evidence, list) and 0 < len(evidence) <= 4, "Cite 1-4 files")
        result = {}
        if request.get("exclusion"):
            result["bound"]=read_json(evidence[0])
            runner=runpy.run_path(str(ROOT / "run-verified-cuda.py"))
            result["engine"]=runner["engine_source"](WORKSPACE)
        return dict(entry=archive(action["action"], evidence, verdict=action["args"]["conclusion"],
                                  reason=action["args"]["limitation"]), **result)
    if op == "wake":
        return {name: sha(content("research/"+name, {".json", ".txt", ".csv", ".md"}))
                for name in request["files"] if label(name) and (ROOT / name).is_file()}
    raise ValueError("Unknown study operation")


if __name__ == "__main__":
    try:
        response = handle(json.loads("".join(sys.argv[1:])))
        print(json.dumps(response, allow_nan=False))
    except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(error=str(exc)[:350])))
