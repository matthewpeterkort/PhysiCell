"""Smoke-test Python tool invocations advertised in Markdown."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL_COMMAND = re.compile(
    r"(?:^|[\s`])(?:[\w./~-]*/)?python(?:3(?:\.\d+)?)?[ \t]+"
    r"(?:(tools/[\w./-]+\.py)|-m[ \t]+(tools(?:\.[a-zA-Z_]\w*)+))"
    r"(?=$|[\s`])"
)


def tool_invocations(markdown):
    for script, module in TOOL_COMMAND.findall(markdown):
        yield (script,) if script else ("-m", module)


def documented_tools():
    commands = {}
    for directory in ("docs", "examples"):
        for doc in sorted((ROOT / directory).rglob("*.md")):
            for invocation in tool_invocations(doc.read_text(encoding="utf-8")):
                commands.setdefault(invocation, set()).add(str(doc.relative_to(ROOT)))
    return sorted(commands.items())


@pytest.mark.parametrize(("markdown", "invocation"), [
    ("`python tools/example.py --flag`", ("tools/example.py",)),
    ("`python3 -m tools.models.convert_example input.xml`", ("-m", "tools.models.convert_example")),
    (".venv/bin/python tools/visualization/render_svg.py", ("tools/visualization/render_svg.py",)),
    ("/opt/venv/bin/python3.13 -m tools.models.convert_example", ("-m", "tools.models.convert_example")),
])
def test_extract_tool_invocation(markdown, invocation):
    assert list(tool_invocations(markdown)) == [invocation]


DOCUMENTED_TOOLS = documented_tools()


@pytest.mark.parametrize(("invocation", "docs"), DOCUMENTED_TOOLS, ids=[" ".join(args) for args, _ in DOCUMENTED_TOOLS])
def test_documented_tool_starts(invocation, docs):
    env = os.environ.copy()
    if invocation[0] != "-m":
        # Strip checkout-root entries that could mask imports in direct scripts.
        paths = env.get("PYTHONPATH", "").split(os.pathsep)
        env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path and (ROOT / path).resolve() != ROOT)
    result = subprocess.run(
        [sys.executable, *invocation, "--help"], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, f"{' '.join(invocation)} in {', '.join(sorted(docs))}\n{result.stderr}"
