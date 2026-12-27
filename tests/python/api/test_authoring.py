"""Exercise future authoring attributes on a private, tagged copy of the schema."""

import os
import shutil
import subprocess
import sys

import pytest

from tools.codegen import generate_flatbuffers as gen

TABLES = """
table Rate {
  target:string;
  amount:double = null;
}
table ActorTraits {
  attack:[Rate] (profile_block, map_key: "target", map_value: "amount", reference: "cells", preserve_empty);
  values:[double] (profile_block, scalar_or_vector, preserve_empty);
  enabled:bool = null (profile_block);
}
table Actor {
  name:string (identifier: "cells");
  parent:string (reference: "cells", preserve_empty);
  label:string;
  traits:ActorTraits (inline_fields);
  updates:[Rate] (map_key: "target", sequence_role: "repeated_updates");
}
table Model {
  actors:[Actor] (map_key: "name", preserve_empty);
}
root_type Model;
file_identifier "PCM2";
"""


@pytest.mark.parametrize(("before", "after"), [
    ('map_key: "target"', 'map_key: "unknown"'),
    ('map_key: "target"', 'map_key: "amount"'),
    ('map_value: "amount"', 'map_value: "unknown"'),
    ('map_key: "target", ', ''),
    ('amount:double', 'other:string;\n  amount:double'),
    ('reference: "cells"', 'reference: "typo"'),
    ('label:string;', 'enabled:string;'),
    ('label:string;', 'loop:Actor (inline_fields);'),
    ('"repeated_updates"', '"bogus"'),
    ('scalar_or_vector', 'scalar_or_vector: 1'),
    ('scalar_or_vector', 'unknown'),
    ('profile_block, scalar_or_vector, preserve_empty', 'profile_block'),
])
def test_invalid_contract(before, after):
    with pytest.raises(ValueError, match="PC002"):
        gen.read_contract({"model.fbs": TABLES.replace(before, after)})


@pytest.mark.parametrize("declaration", ["", 'file_identifier "PCM1";'])
def test_generate_requires_pcm2(tmp_path, monkeypatch, declaration):
    schema = tmp_path / "model.fbs"
    schema.write_text(TABLES.replace('file_identifier "PCM2";', declaration))
    monkeypatch.setattr(gen, "SCHEMAS", [schema])
    with pytest.raises(ValueError, match="generation requires PCM2"):
        gen.generate("unused-flatc", tmp_path)


def test_tagged_constructor_and_dict():
    import physicell_api as api
    from physicell import Model

    cell = api.Cell(parent="cd8_t_cell", motility=api.Motility(speed=2))
    assert cell.parent == api.Cell(parent="cd8_t_cell").parent
    assert cell.traits.motility.speed == 2
    assert Model(settings=api.Model(cells={"cell": cell})).to_object().cells[0].traits.motility.speed == 2
    with pytest.raises(TypeError):
        api.Cell(parent_type="b")


def test_constructors_require_typed_records(tmp_path):
    import physicell_api as api
    from physicell import Model

    with pytest.raises(ValueError, match=r"secretion.oxygen: expected an api.Secretion"):
        api.Cell(secretion={"oxygen": {"uptake": 10}})
    with pytest.raises(TypeError, match="expects an api.Model"):
        Model(settings={"cells": {"tumor": api.Cell()}})
    with pytest.raises(ValueError, match=r"cells.tumor: expected an api.Cell"):
        api.Model(cells={"tumor": {"secretion": {}}})
    with pytest.raises(ValueError, match=r"death\[0\]: expected an api.Death"):
        api.Cell(death=[{"model": "apoptosis", "rate": 0}])

    source = tmp_path / "model.yaml"
    source.write_text("cells: {tumor: {secretion: {oxygen: {uptake: 10}}}}")
    candidate = api.Model(cells={"tumor": api.Cell(secretion={"oxygen": api.Secretion(uptake=10)})})
    assert Model.from_yaml(source).to_bytes() == Model.from_object(candidate).to_bytes()


def test_generated_projections(tmp_path, monkeypatch):
    flatc = os.getenv("FLATC") or shutil.which("flatc") or gen.ROOT / "build/flatbuffers/bin/flatc"
    if not shutil.which(str(flatc)):
        pytest.skip("Requires pinned flatc")
    schemas = tmp_path / "schema"
    shutil.copytree(gen.ROOT / "src/schema", schemas)
    model = schemas / "model.fbs"
    prefix, fields = model.read_text().split("table Model {")
    model.write_text(prefix + TABLES.replace("  actors:", "  " + fields.split("}")[0] + "  actors:"))
    monkeypatch.setattr(gen, "SCHEMAS", sorted(schemas.glob("*.fbs")))
    gen.generate(str(flatc), tmp_path)
    reader = tmp_path / "reader"
    source = tmp_path / "reader.cpp"
    driver = (gen.ROOT / "tests/cpp/schema_reader.cpp").read_text()
    source.write_text('#include "physicell_api/yaml_generated.h"\n' +
                      driver.replace("if (argc != 5)", PROFILE_CHECK + "if (argc != 5)"))
    subprocess.run([os.getenv("CXX", "c++"), "-std=c++20", "-Isrc/core", "-Ithird_party/flatbuffers/include",
                    f"-I{tmp_path / gen.CPP.parent}", source, "src/core/io/input/yaml_config.cpp",
                    "src/core/io/input/model_config.cpp", "-lyaml", "-o", reader], check=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path / gen.PYTHON.parent, gen.ROOT / "src/python"))))
    subprocess.run([sys.executable, "-c", EXERCISE], cwd=tmp_path, env=env, check=True)


PROFILE_CHECK = """
    physicell_api::ActorTraitsT parent, local, sibling;
    parent.enabled = true;
    parent.values = {2.0};
    parent.attack.emplace_back(std::make_unique<physicell_api::RateT>())->target = "a";
    local.enabled = false;
    local.attack_present = true;
    substitute_profile(local, parent);
    substitute_profile(sibling, parent);
    if (local.enabled.value() || !local.attack.empty() || !local.has_attack() ||
        local.values != parent.values || !sibling.enabled.value() ||
        sibling.attack.size() != 1 || sibling.attack.front() == parent.attack.front()) return 3;
    sibling.attack.front()->target = "b";
    if (parent.attack.front()->target != "a") return 4;
"""


EXERCISE = '''
from copy import deepcopy
from pathlib import Path
import subprocess

import pytest
import physicell_api as api
from physicell import Model, messages

data = {"z": api.Actor(label="CD8 T cell", attack={"z": 0, "a": 1}, values=2, enabled=False,
                      updates=[api.Rate(target="a", amount=1), api.Rate(target="a", amount=2)]),
        "a": api.Actor(parent="z", attack=[], values=[])}
model = Model(settings=api.Model(actors=data))
rows = model.settings["actors"]
assert list(rows) == ["z", "a"]
assert list(rows["z"]["attack"]) == ["z", "a"]
assert len(rows["z"]["updates"]) == 2
rows["z"]["attack"]["a"] = 3
assert model.to_object().actors[0].traits.attack[1].amount == 3
assert rows["a"]["values"] == []
assert rows["z"]["values"] == 2
assert "name" not in rows["z"]
assert "traits" not in rows["z"]
raw = model.to_bytes()
assert raw[4:8] == b"PCM2"
expected = messages.plain(model.settings)
assert Model.from_object(messages.to_object(expected)).to_bytes() == raw
assert Model.from_object(deepcopy(model.to_object())).to_bytes() == raw
Path("input.bin").write_bytes(raw)
Path("input.yaml").write_text(model.to_yaml())
def read():
    return subprocess.run(["./reader", "input.yaml", "input.bin", "yaml.bin", "binary.bin"])
assert read().returncode == 0
for filename in ["yaml.bin", "binary.bin"]:
    obj = api.Model.InitFromPackedBuf(Path(filename).read_bytes())
    assert messages.plain(Model.from_object(obj).settings) == expected
Path("input.yaml").write_text("actors: {z: {attack: []}}")
assert read().returncode == 0
assert api.Model.InitFromPackedBuf(Path("yaml.bin").read_bytes()).actors[0].traits.attack == []
for invalid in ["CD8 T cell", "a__b", "a_", "2cell", "é", "a-b"]:
    with pytest.raises(ValueError):
        Model(settings=api.Model(actors={invalid: api.Actor()})).validate()
    Path("input.yaml").write_text("actors: {" + invalid + ": {}}")
    assert read().returncode == 1
for invalid in ["{z: {name: a}}", "{z: {}, z: {}}", "{z: {traits: {}}}", "{z: {parent: Bad}}"]:
    Path("input.yaml").write_text("actors: " + invalid)
    assert read().returncode == 1
Path("input.yaml").write_text("actors: {}")
Path("input.bin").write_bytes(raw[:4] + b"xxxx" + raw[8:])
assert read().returncode == 1
with pytest.raises(ValueError):
    api.Model.InitFromPackedBuf(Path("input.bin").read_bytes())
'''
