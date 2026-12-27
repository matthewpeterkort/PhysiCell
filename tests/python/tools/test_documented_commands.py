"""Smoke-test direct Python tool invocations advertised in Markdown."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DIRECT_TOOL = re.compile(r"(?:^|[\s`])python(?:3(?:\.\d+)?)?\s+(tools/[\w./-]+\.py)\b")


def documented_tools():
    commands = {}
    for directory in ("docs", "examples"):
        for doc in sorted((ROOT / directory).rglob("*.md")):
            for script in DIRECT_TOOL.findall(doc.read_text(encoding="utf-8")):
                commands.setdefault(script, set()).add(str(doc.relative_to(ROOT)))
    return sorted(commands.items())


@pytest.mark.parametrize(("script", "docs"), documented_tools(), ids=lambda value: value if isinstance(value, str) else None)
def test_documented_direct_tool_starts(script, docs):
    # Preserve package search paths but strip any checkout-root entry that could
    # mask imports which work only when the tool is run as a module.
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        path for path in paths if path and (ROOT / path).resolve() != ROOT
    )}
    result = subprocess.run(
        [sys.executable, script, "--help"], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, f"{script} in {', '.join(sorted(docs))}\n{result.stderr}"
