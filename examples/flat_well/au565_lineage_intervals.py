"""Export AU565 phase intervals using the published tHMM spreadsheet importer."""

import argparse
import ast
import csv
import math
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

DOSES_NM = {"Gemcitabine_Control": 0, "Gem5uM": 5, "Gem10uM": 10, "Gem30uM": 30}


def plate_files(collections):
    """Use the authors' exact file lists for the four gemcitabine conditions."""
    result = {}
    for assignment in ast.parse(collections.read_text()).body:
        if not isinstance(assignment, ast.Assign) or not isinstance(assignment.targets[0], ast.Tuple):
            continue
        name = assignment.targets[0].elts[0]
        if isinstance(name, ast.Name) and name.id in DOSES_NM:
            groups = ast.literal_eval(assignment.value.args[0])
            result[DOSES_NM[name.id]] = sorted({file for group in groups for file in group})
    if result.keys() != set(DOSES_NM.values()):
        raise ValueError("Expected the published tHMM gemcitabine file lists")
    return result


def cell_start(cell, starts):
    if cell not in starts:
        if cell.parent is None:
            starts[cell] = (0, 0)
        else:
            start, generation = cell_start(cell.parent, starts)
            parent_duration = sum(time for time in cell.parent.obs[2:4] if math.isfinite(time))
            starts[cell] = (start + parent_duration, generation + 1)
    return starts[cell]


def lineage_rows(checkout):
    package = ModuleType("_au565_thmm")
    package.__path__ = [str(checkout / "lineage")]
    sys.modules[package.__name__] = package
    load = import_module(f"{package.__name__}.LineageInputOutput").import_exp_data
    source = checkout / "lineage" / "data" / "LineageData"
    for dose, files in sorted(plate_files(checkout / "lineage" / "Lineage_collections.py").items()):
        for file in files:
            plate = file[2:5]
            for index, tree in enumerate(load(source / f"{file}.xlsx")):
                starts = {}
                indices = {cell: i for i, cell in enumerate(tree)}
                for cell in tree:
                    start, generation = cell_start(cell, starts)
                    g1, sg2, g1_hours, sg2_hours, *_ = cell.obs
                    for phase, hours, code in (("G1", g1_hours, g1), ("SG2", sg2_hours, sg2)):
                        if not math.isfinite(hours):
                            continue
                        if math.isnan(code):
                            outcome = "censor"
                        elif code == 0:
                            outcome = "death"
                        else:
                            outcome = "advance"
                        residual = generation == 0 and (phase == "G1" or not math.isfinite(g1_hours))
                        offset = g1_hours if phase == "SG2" and math.isfinite(g1_hours) else 0
                        daughters = sum(node is not None for node in (cell.left, cell.right)) if phase == "SG2" else 0
                        yield (dose, plate, file, index, int(residual), phase, hours, outcome, start + offset, generation,
                               daughters, indices[cell], indices.get(cell.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Trusted local checkout of the authors' tHMM repository")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dose_nM", "plate", "file", "lineage", "founder", "phase", "duration_hours", "outcome",
                         "phase_entry_hours", "generation", "recorded_daughters", "cell_index", "parent_index"))
        writer.writerows(lineage_rows(args.checkout.resolve()))


if __name__ == "__main__":
    main()
