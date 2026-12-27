"""Handwritten records, serialization and run artifacts."""

import pytest

from tools.validation.check_python_api import violations

PACKAGE = "src/python/physicell/"


@pytest.mark.parametrize(
    "source",
    [
        "class Metabolism: pass",
        "class ImmuneConfig: pass",
        "class ImmuneResponse: threshold: float",
        "import physicell as pc\nclass Wrapper: record = pc.Model()",
        "from dataclasses import dataclass as record\n@record(frozen=True)\nclass Config: pass",
        "import dataclasses as dc\n@dc.dataclass\nclass NewConfig: pass",
        "import attrs as a\n@a.define\nclass Record: pass",
        "from pydantic import BaseModel as Base\nclass ReactionConfig(Base): pass",
        "import typing as t\nclass Record(t.TypedDict): pass",
        "from typing import NamedTuple as Tuple\nData = Tuple('Data', [])",
        "import physicell as pc\nclass Protein(pc.ProteinProduction): pass",
        "from physicell._generated import Model as M\nclass Custom(M): pass",
        "from dataclasses import make_dataclass as make\nData = make('Data', [])",
    ],
)
def test_generated_records_only(source):
    path = PACKAGE + "runner.py"
    (issue,) = violations(path, source)
    assert issue.startswith(f"{path}:{source.count(chr(10)) + 1}: PC301 ")
    assert "\nFix: " in issue and "make flatbuffers" in issue


@pytest.mark.parametrize(
    "source",
    [
        "import flatbuffers as fb\nfb.Builder(1024)",
        "from flatbuffers.builder import Builder as B\nB(0)",
        "model.to_object().Pack(builder)",
        "from physicell._generated import Model as M\nM.InitFromPackedBuf(data)",
        "import physicell as pc\nvars(pc.Metabolism())",
        "mapping = {'max_rate': 'maxRate', 'half_saturation': 'halfSaturation'}",
        "from physicell._generated._contract import FIELDS as fields",
        "from physicell._generated import _contract as contract",
        "import physicell as pc\npc._generated._contract.FIELDS",
        "from yaml import safe_load as parse\nparse(text)",
        "import yaml as y\ny.dump(data)",
        "Model.from_yaml(path)",
        "model.to_yaml()",
        "model.to_bytes()",
        "native.validate_flatbuffer(buffer)",
        "import physicell_cuda._native as native",
    ],
)
def test_read_write_and_run_through_model(source):
    path = PACKAGE + "composition.py"
    (issue,) = violations(path, source)
    assert issue.startswith(f"{path}:{source.count(chr(10)) + 1}: PC302 ")
    assert "\nFix: " in issue and "physicell/" in issue


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("tools/tool.py", "from physicell import Model as M\nM.from_xml(filename)"),
        ("tools/tool.py", "Model.from_yaml(out / 'model.bin')"),
        ("tools/tool.py", "model.simulate(output_dir=out)\n(out / 'model.yaml').read_bytes()"),
        ("tools/tool.py", "(out / 'model.bin').read_text()"),
        (PACKAGE + "runner.py", "(directory / 'model.yaml').write_text(model.to_yaml())"),
    ],
)
def test_artifact_format(path, source):
    (issue,) = violations(path, source)
    assert issue.startswith(f"{path}:{source.count(chr(10)) + 1}: PC703 ")
    assert "\nFix: " in issue


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("tools/tool.py", "import yaml\nyaml.safe_load((inputs / 'model.yaml').read_text())"),
        (PACKAGE + "model.py", "import flatbuffers\nclass Model: pass\nobj.Pack(flatbuffers.Builder(0))"),
        (PACKAGE + "runner.py", "import dataclasses as d\n@d.dataclass\nclass RunResult: pass"),
        (PACKAGE + "runner.py", "(directory / 'model.bin').write_bytes(model_buffer)"),
        (PACKAGE + "messages.py", "from physicell._generated._contract import FIELDS\nclass Settings: pass"),
        (
            PACKAGE + "composition.py",
            "import physicell as pc\ndef add(): return deepcopy(pc.Metabolism())",
        ),
        (PACKAGE + "composition.py", "# class Model: pass\n'flatbuffers.Builder(1)'"),
        (PACKAGE + "snapshot.py", "class OutputReader: pass"),
    ],
)
def test_runtime_neighbors(path, source):
    assert not list(violations(path, source))


def test_composition_is_function_only():
    (issue,) = violations(PACKAGE + "composition/edit.py", "class Local: pass")
    assert "PC301" in issue
