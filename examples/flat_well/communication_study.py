"""Cross physical contact, secretion and reception, then transfer a measured cell-free aliquot."""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path

from physicell import ConditionedMedium, LiquidEvent, MediumTransfer, Model, WellFluid
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, events, frames, records, run_case
else:
    from assay_case import HERE, events, frames, records, run_case

CONFIG = HERE / "profiles/components/communication-controls.yaml"


def culture(data, folder, *, release=True, sense=True, touching=False, contact=True, fed=True, only=None):
    model = Model.from_yaml(HERE / data["model"], input_root=HERE.parents[1])
    definitions = {d["name"]: d["phenotype"] for d in model.settings["cell_definitions"]}
    sender = definitions[data["sender"]]
    receiver = definitions[data["receiver"]]
    if not release:
        source = next(m for m in sender["metabolism"]["membrane"] if m["substrate"] == data["ligand"])
        source["kout"] = 0
    if not fed:
        nutrients = model.settings["microenvironment_setup"]["substrates"]
        next(f for f in nutrients if f["name"] == data["nutrient"])["initial_condition"] = 0
    chemistry = receiver["intracellular_chemistry"]
    if not sense:
        next(r for r in chemistry["reactions"] if r["name"] == "sense")["rate"] = 0
    if not contact:
        reaction = next(r for r in chemistry["reactions"] if r["name"] == "activate_kinase")
        reaction["regulators"] = [r for r in reaction["regulators"] if r["source"] != "membrane_contacts"]
    positions = model.settings["initial_conditions"]["cell_positions"]
    rows = records(model.input_root / positions["folder"] / positions["filename"])
    if touching:
        rows[0]["x"] = float(rows[1]["x"]) - data["contact_separation_um"]
    if only:
        rows = [r for r in rows if r["type"] == only]
    path = folder.with_suffix(".csv")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    positions.update(filename=path.name, folder=str(path.parent.resolve()))
    return model


def summarize(folder, data):
    history = []
    for frame in frames(folder):
        material = frame.well_material_fmol()
        pools = material["intracellular"]
        ligand = data["ligand"]
        amount = material["field"][ligand] + pools["membrane_" + ligand] + pools["chemical_pool_precursor"]
        columns = {c["name"] for c in frame.metadata["cells"]["columns"]}
        positions = frame.cell_column("position")
        wet = frame.cell_liquid_columns()
        areas = frame.cell_column("plate_area_um2")
        radii = [math.sqrt(a / math.pi) for a in areas]
        for i, cell_id in enumerate(frame.cell_column("ID")):
            overlaps = sum(math.dist(positions[i], pos) < radii[i] + radii[j]
                           for j, pos in enumerate(positions) if i != j)
            values = {key: float(frame.cell_column(key)[i]) if key in columns else None for key in data["readouts"]}
            history.append(dict(time_min=frame.simulation_time, cell_id=int(cell_id), ligand_total_fmol=amount,
                                x_um=float(positions[i, 0]), y_um=float(positions[i, 1]), z_um=float(positions[i, 2]),
                                wet_column=int(wet[i]) if wet is not None else None,
                                dead=int(frame.cell_column("dead")[i]), footprint_overlaps=overlaps,
                                **{f"{k}_fmol": v for k, v in material["field"].items()}, **values))
    write_rows(folder / "trace.csv", history)
    entry = [float(x["time"]) for x in events(folder, "cell_fate.csv")
             if x["event"] == "phase_change" and x["phase_index"] == "1"]
    divisions = [float(x["time"]) for x in events(folder, "lineage.csv") if x["event"] == "division"]
    return dict(arm=folder.name, entry_min=min(entry, default=None), divisions=len(divisions),
                first_division_min=min(divisions, default=None),
                final_ligand_fmol=history[-1][data["ligand"] + "_fmol"],
                peak_receptor_fmol=max(r["chemical_pool_active_receptor"] for r in history),
                peak_kinase_fmol=max(r["chemical_pool_active_kinase"] for r in history))


def run(output, executable, config=CONFIG, capacity=32):
    data = read_input(config)
    output.mkdir(parents=True)
    rows, ledger = [], []
    for name, options in (("open", {}), ("closed", dict(release=False)), ("blocked", dict(sense=False)),
                          ("starved", dict(fed=False)),
                          ("contact", dict(touching=True)), ("uncoupled", dict(touching=True, contact=False))):
        folder = output / name
        model = culture(data, folder, **options)
        run_case(folder, executable, model, capacity)
        rows.append(summarize(folder, data))
    sample, transfer = LiquidEvent.read(data["sample"]), MediumTransfer(**data["transfer"])
    for name, enabled in (("conditioned", True), ("mock", False)):
        donor = output / (name + "-donor")
        source = culture(data, donor, only=data["sender"], release=enabled)
        plan = replace(WellFluid.read(source.settings["well_fluid"]), events=(sample,))
        source.settings["well_fluid"] = plan._settings()
        run_case(donor, executable, source, capacity)
        bank = ConditionedMedium(source, donor / "native")
        receiver = output / name
        target = bank.deliver(culture(data, receiver, only=data["receiver"]), transfer)
        run_case(receiver, executable, target, capacity)
        rows.append(summarize(receiver, data))
        for location, model, event, role in ((donor, source, sample, "donor"), (receiver, target,
                WellFluid.read(target.settings["well_fluid"]).events[0], "recipient")):
            dt = float(model.settings["overall"]["dt_diffusion"])
            first = next(frames(location))
            amounts = liquid_receipts(location / "native/medium_events.csv", model, first)
            for field in first.substrates:
                _, before, after = amounts[round(event.time / dt), field.name]
                removed = before * event.withdraw_ml / first.metadata["well_fluid"]["volume_ml"]
                ledger.append(dict(arm=name, well=role, field=field.name, opening_fmol=before, withdrawn_fmol=removed,
                                   added_fmol=after - before + removed, committed_fmol=after))
    write_rows(output / "comparison.csv", rows)
    write_rows(output / "transfers.csv", ledger)
    return rows, ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=32)
    run(**vars(parser.parse_args()))
