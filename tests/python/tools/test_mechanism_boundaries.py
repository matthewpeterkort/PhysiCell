"""Mandatory native reader selection."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def audit(tmp_path, body, *options):
    """Run real collection, selection and reports against an isolated test module."""
    root = Path(__file__).resolve().parents[3]
    shutil.copy(root / "tests/python/conftest.py", tmp_path)
    (tmp_path / "mechanism_cases.py").write_text("""
from pathlib import Path
CLI = Path(__file__)

def validate_flatbuffer(case, error):
    case.append("flatbuffer")

def validate_yaml(case, directory, error):
    case.append("yaml")
""")
    (tmp_path / "test_contract.py").write_text("import pytest\n" + body)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(root / d) for d in ("src/python", "tests/python")),
        PHYSICELL_TEST_EXTENSION=str(tmp_path / "missing.so"),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--require-native",
            "--native-contracts",
            "-m",
            "native and not gpu",
            *options,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
        stdout=subprocess.PIPE,
    )


PAIRED = """
@pytest.mark.native
@pytest.mark.parametrize("case", [[], {}])
def test_pair(case, validate_input):
    pass
"""


def test_both_readers_execute(tmp_path):
    result = audit(
        tmp_path,
        """
@pytest.fixture
def native_extension():
    return object()

@pytest.mark.native
def test_reader(validate_input, request):
    case = []
    validate_input(case)
    assert case == [request.node.callspec.params["validate_input"]]
""",
    )
    assert result.returncode == 0 and "2 passed" in result.stdout, result.stdout


def test_native_collection_with_specific_exceptions(tmp_path):
    result = audit(
        tmp_path,
        PAIRED
        + """
@pytest.mark.native_yaml
def test_yaml(): pass
@pytest.mark.native
@pytest.mark.native_binary
def test_binary(native_extension): pass
""",
        "--collect-only",
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("body", "options", "message"),
    [
        (PAIRED.replace("@pytest.mark.native", ""), ["--collect-only"], "missing native marker"),
        (PAIRED, ["--collect-only", "-k", "yaml"], "deselected"),
        (
            PAIRED.replace(
                "@pytest.mark.native",
                '@pytest.mark.native\n@pytest.mark.parametrize("validate_input", ["yaml"])',
            ),
            ["--collect-only"],
            "expected flatbuffer and yaml",
        ),
        (
            PAIRED + "\n@pytest.mark.native\ndef test_direct(): model.validate_native()",
            ["--collect-only"],
            "bypasses",
        ),
        (PAIRED + "\ndef test_direct(): launch(cli, '--validate', path)", ["--collect-only"], "bypasses"),
        (
            PAIRED.replace("@pytest.mark.native", "@pytest.mark.native\n@pytest.mark.skip"),
            [],
            "required validation skipped",
        ),
        (PAIRED, [], "missing PHYSICELL_TEST_EXTENSION"),
        (
            '@pytest.mark.native\n@pytest.mark.parametrize("validate_input", ["flatbuffer", "yaml"])\n'
            "def test_empty(validate_input): pass",
            [],
            "call validate_input(model)",
        ),
    ],
)
def test_native_contract_gate(tmp_path, body, options, message):
    result = audit(tmp_path, body, *options)
    assert result.returncode != 0
    assert ": PC001 " in result.stdout and "Fix: " in result.stdout and message in result.stdout, (
        result.stdout
    )
