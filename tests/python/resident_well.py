"""Common native well fixtures, using the CLI selected by the test workflow."""

import csv

from physicell import Snapshot
from resident_cases import ROOT, launch


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def simulate(path, output, *flags):
    result = launch(ROOT / "project_gpu", path, "--run-dir", output, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "32", *flags, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout
    return Snapshot(output / "final.json")


def values(frame, column):
    return frame.cell_column(column).ravel().tolist() if frame.cell_count else []
