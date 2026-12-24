"""Read the published AU565 dose series and the independent tHMM lineage release."""

import ast
import hashlib
import math
import sys
from importlib import import_module
from types import ModuleType

import numpy as np
import pandas as pd

DOSES = (0, 0.25, 1, 2.5, 5, 10, 30, 100)
# DrugResponseModel.jl 377638d2 and tHMM 5efb3ea1. Pin content even in exported archives.
POPULATION = "1bddcbf7cc4efac71fcbfaff2f8a96843ceb0e833969db0b3c58406ec119e62f"
DURATIONS = "e69ea48d07dda6e5237362e6fe4fb403830d9824f3c2c96f38a54659e4cd1940"
IMPORTER = "fd1db4c5d9ada321d78843953e363396bfd45d2f7c903293ff8881a902ae863b"
WORKBOOKS = "10b151daefc2a0d5cdd78613dab6ccd471fb3d3f617918dbfa71fad31c0a4ccf"


def verify(paths, expected):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    if digest.hexdigest() != expected:
        raise ValueError(f"Source files differ from the pinned release under {paths[0].parent}")


def population(source):
    concentrations = source / "concentrations.csv"
    verify([*sorted(source.glob("Gemcitabine*.csv")), concentrations], POPULATION)
    doses = pd.read_csv(concentrations, index_col=0).loc["gemcitabine"].to_numpy(float)
    if tuple(doses) != DOSES:
        raise ValueError("Unexpected gemcitabine dose order")
    frames = []
    for rep in (1, 2, 3):
        # The Julia get_data importer treats _pop as N/N0, and the other file as percent.
        counts = pd.read_csv(source / f"Gemcitabine{rep}_pop.csv", index_col="time")
        phase = pd.read_csv(source / f"Gemcitabine{rep}.csv", index_col="time")
        if (not counts.index.equals(phase.index) or not counts.index.is_unique
                or not counts.index.is_monotonic_increasing or not np.isfinite(counts.index).all()
                or 0 not in counts.index):
            raise ValueError(f"Invalid or unmatched count and phase acquisition times for R{rep}")
        for trial, dose in enumerate(doses, 1):
            name = f"trial{trial}"
            frames.append(pd.DataFrame(dict(well=f"R{rep}-T{trial}", replicate=rep, dose_nM=dose,
                                            minutes_since_dosing=counts.index * 60, field="sampled",
                                            relative_population=counts[name], sg2_fraction=phase[name] / 100)))
    return pd.concat(frames, ignore_index=True)


def durations(workbook):
    """Keep all source rows. Only a positive, consistent pair defines a complete cycle."""
    verify([workbook], DURATIONS)
    groups = {"CONTROL": 0, "GEM5": 5, "GEM10": 10}
    sheets = pd.read_excel(workbook, sheet_name=list(groups), engine="openpyxl")
    rows = []
    for name, table in sheets.items():
        table.columns = ["g1_h", "sg2_h", "cycle_h"]
        incomplete = table.isna().any(axis=1) | (table <= 0).any(axis=1)
        consistent = np.isclose(table.g1_h + table.sg2_h, table.cycle_h)
        status = np.select([incomplete, ~consistent], ["incomplete", "sum mismatch"], default="complete")
        rows.append(table.assign(sheet=name, row=table.index + 2, dose_nM=groups[name], status=status))
    return pd.concat(rows, ignore_index=True)


def _workbooks(path):
    # The collection labels say uM. The AU565 plate map and the experiment use nM.
    doses = {"Gemcitabine_Control": 0, "Gem5uM": 5, "Gem10uM": 10, "Gem30uM": 30}
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Tuple):
            name = statement.targets[0].elts[0].id
            if name in doses:
                for group in ast.literal_eval(statement.value.args[0]):
                    for field in group:
                        yield field, doses[name]


def _cells(tree):
    starts = {}
    indices = {cell: i for i, cell in enumerate(tree)}

    def birth(cell):
        if cell not in starts:
            if cell.parent is None:
                starts[cell] = (0, 0)
            else:
                start, generation = birth(cell.parent)
                duration = sum(h for h in cell.parent.obs[2:4] if math.isfinite(h))
                starts[cell] = (start + duration, generation + 1)
        return starts[cell]

    for cell in tree:
        start, generation = birth(cell)
        g1_exit, sg2_exit, g1, sg2, *_ = cell.obs
        duration = sum(h for h in (g1, sg2) if math.isfinite(h))
        death = g1_exit == 0 or sg2_exit == 0
        yield dict(cell=indices[cell], mother=indices.get(cell.parent), generation=generation,
                   start_h=start, end_h=start + duration, g1_h=g1, sg2_h=sg2,
                   initial_phase="G1" if math.isfinite(g1) else "SG2",
                   outcome="death" if death else "division" if sg2_exit == 1 else "censored")


def lineages(root):
    source = root / "lineage"
    collections = source / "Lineage_collections.py"
    verify([source / "CellVar.py", source / "LineageInputOutput.py", collections], IMPORTER)
    books = dict(_workbooks(collections))
    data = source / "data" / "LineageData"
    verify([data / f"{field}.xlsx" for field in sorted(books)], WORKBOOKS)
    # Load just the authors' spreadsheet reader. Their package initializer fits unrelated models.
    package = ModuleType("_au565_thmm")
    package.__path__ = [str(source.resolve())]
    sys.modules[package.__name__] = package
    reader = import_module(f"{package.__name__}.LineageInputOutput").import_exp_data
    rows = []
    for field, dose in sorted(books.items()):
        for index, tree in enumerate(reader(data / f"{field}.xlsx")):
            rows.extend(dict(dose_nM=dose, replicate=int(field[2:5]) - 5,
                             field=field, lineage=index, **cell) for cell in _cells(tree))
    return pd.DataFrame(rows)


def lineage_summary(cells):
    """One row per replicate, with eligibility and observed events kept explicit."""
    rows = []
    for (dose, rep), group in cells.groupby(["dose_nM", "replicate"]):
        founders = group[group.generation == 0]
        first = group[group.generation == 1]
        paired = first[first.outcome == "division"].dropna(subset=["g1_h", "sg2_h"])
        sg2 = founders[founders.initial_phase == "SG2"]
        early = (sg2.outcome == "division") & (sg2.end_h <= 12)
        deaths = group[(group.outcome == "death") & (group.end_h <= 96)]
        rows.append(dict(dose_nM=dose, replicate=rep, founders=len(founders), initial_sg2=len(sg2),
                         initial_sg2_divided_12h=early.sum(), first_daughters=len(first), complete=len(paired),
                         complete_fraction=len(paired) / len(first) if len(first) else np.nan,
                         g1_h=paired.g1_h.mean(), sg2_h=paired.sg2_h.mean(),
                         correlation=paired.g1_h.corr(paired.sg2_h) if len(paired) > 1 else np.nan,
                         deaths=len(deaths), deaths_per_start=len(deaths) / len(founders) if len(founders) else np.nan))
    return pd.DataFrame(rows)
