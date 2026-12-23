"""Cross founder covariance, joint sister partition and inherited production capacity."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from itertools import chain, product
from statistics import mean

import numpy as np
from physicell import Model
from physicell.founders import FounderPlan, materialize_founder_csv
from physicell.lineage import WellHistory, read_events
from physicell.study_profiles import canonical, read_input
from resident_cases import ROOT
from well_cases import frames

HERE = ROOT / "examples/flat_well"
CONFIG = ROOT / "tests/fixtures/wells/recipes.yaml#inheritance-controls"


def models(c, output):
    """Materialize once per covariance arm. Keep the plate seed independent of simulation seeds."""
    output.mkdir(parents=True)
    settings = read_input(HERE / c["model"])
    settings["domain"].update(c["domain"])
    clock = settings["overall"]
    clock["max_time"] = c["end_min"] - clock["dt_diffusion"] / 2
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["mechanics"] = c["mechanics"]
    chemistry = phenotype["intracellular_chemistry"]
    # Keep transcription continuous to isolate the requested sources of variation.
    chemistry.pop("gene_expression")
    chemistry["species"].extend(c["species"])
    chemistry["reactions"].append(c["turnover"])
    target, = phenotype["protein_synthesis"]["proteins"]
    target.update(c["protein"])
    target["regulators"].extend(c["regulators"])
    for label, mode in (("frozen", "whole_rows"), ("shuffled", "within_stratum_shuffle")):
        plate = (output / f"{label}.csv").resolve()
        plan = FounderPlan.read(dict(c["founders"], mode=mode, output=str(plate)))
        receipt = materialize_founder_csv(plan, c["positions"], plate, root=HERE)
        plate.with_suffix(".json").write_text(canonical(asdict(receipt)))
        settings["initial_conditions"]["cell_positions"].update(folder=str(plate.parent), filename=plate.name)
        for joint, variable, seed in product((False, True), (False, True), c["seeds"]):
            if joint != variable or label == "shuffled":
                continue
            arm = "-".join((label, "joint" if joint else "equal", "variable" if variable else "constant", str(seed)))
            case = deepcopy(settings)
            case["options"]["random_seed"] = seed
            p = case["cell_definitions"][0]["phenotype"]
            if joint:
                p["intracellular_chemistry"]["division_partition"] = [c["partition"]]
            if variable:
                p["protein_synthesis"]["expression_capacities"] = c["capacity_variation"]
            yield arm, Model(settings=case, input_root=HERE.parents[1]), variable


def trace(folder, c, variable):
    """Follow stable IDs and biological generations. A division yields two birth records."""
    names = c["partition"]["pools"]
    snapshots = frames(folder)
    first = next(snapshots)
    history = WellHistory(first.cell_column("ID"), first.cell_column("dead"), read_events(folder / "native"))
    birth, previous, mothers = {}, {}, {}
    for frame in chain((first,), snapshots):
        ids = frame.cell_column("ID")
        t = frame.simulation_time
        history.reconcile(t, ids, frame.cell_column("dead"))
        inventory = np.stack([frame.cell_column("chemical_pool_" + name) for name in names], axis=1)
        capacity = frame.cell_column("expression_capacity_cyclin") if variable else np.ones(len(ids))
        for i, cell_id in enumerate(ids.tolist()):
            life = history.current[cell_id]
            if life.key not in birth:
                if life.start != t:
                    raise ValueError("Save each birth to distinguish inheritance from subsequent reactions")
                birth[life.key] = dict(zip(names, inventory[i].tolist(), strict=True), capacity=float(capacity[i]))
                if life.parent is not None:
                    mothers[life.parent] = previous[life.parent]
            previous[life.key] = inventory[i].astype(np.float64)
    rows = []
    sisters = defaultdict(list)
    phase = c["synthesis_phase"]
    for life in history.tracks:
        row = life.outcome(history.time, synthesis_phase=phase)
        age = c["followup_min"]
        marked = life.start + age <= history.time and (row["end_min"] > life.start + age or
                                                     row["outcome"] == "right_censored")
        rows.append(dict(row, **birth[life.key], marked=marked))
        if life.parent:
            sisters[life.parent].append(rows[-1])
    return rows, sisters, mothers


def contrasts(c, births, sisters, mothers):
    """Unrelated pairs share the arm, birth bin and generation. Density has no consumer in this fixture."""
    window = c["birth_bin_min"]
    pools = c["partition"]["pools"]
    groups = defaultdict(list)
    for row in births:
        groups[row["generation"], row["start_min"] // window].append(row)
    for key, (a, b) in sisters.items():
        peers = [row for row in groups[a["generation"], a["start_min"] // window] if row["founder"] != a["founder"]]
        error = max(abs(a[p] + b[p] - total) for p, total in zip(pools, mothers[key], strict=True))
        pair = dict(parent_id=key[0], generation=a["generation"], birth_min=a["start_min"],
                    marked_both=a["marked"] and b["marked"], unrelated_births=len(peers),
                    max_error_fmol=error)
        for p in (*pools, "capacity"):
            pair["sister_difference_" + p] = abs(a[p] - b[p])
            pair["unrelated_difference_" + p] = (mean(abs(child[p] - row[p]) for child in (a, b)
                                                      for row in peers) if peers else None)
        complete = [child for child in (a, b) if child["age_at_s_min"] is not None]
        pair["s_entry_difference_min"] = abs(a["age_at_s_min"] - b["age_at_s_min"]) if len(complete) == 2 else None
        yield pair
