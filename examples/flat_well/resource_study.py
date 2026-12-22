"""Trace a finite glucose challenge through maintenance, protein, division and migration."""

import argparse
from pathlib import Path

from physicell import Model
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, events, frames, run_case
else:
    from assay_case import HERE, events, frames, run_case

CONFIG = HERE / "profiles/components/resource-controls.yaml"


def consumers(data, *, single=False, feed=True, empty=False, supplied=False, stronger=False, rule=True,
              make_protein=True, dt=None, clock=None, substeps=None):
    model = Model(settings=read_input(HERE / data["model"]), input_root=HERE.parents[1])
    s = model.settings
    program = s["well_fluid"]
    phenotype = s["cell_definitions"][0]["phenotype"]
    glucose = phenotype["metabolism"]["glycolysis"]["glucose"]
    pool = next(f for f in s["microenvironment_setup"]["substrates"] if f["name"] == glucose)
    if supplied:
        pool["initial_condition"] = program["events"][0]["fresh_mM"][glucose]
    if empty:
        pool["initial_condition"] = 0
    if not feed:
        program["events"] = []
    if single:
        s["initial_conditions"]["cell_positions"]["filename"] = data["single"]
    if stronger:
        s["buffer_model"]["components"][0]["total_mM"] = data["strong_buffer_mM"]
    if not rule:
        del s["cell_rules"]
    if not make_protein:
        phenotype["protein_synthesis"]["capacity_fmol_residues_per_min"] = 0
    if dt is not None:
        clocks = s["overall"]
        end = float(clocks["max_time"]) + float(clocks["dt_diffusion"]) / 2
        clocks.update(dt_diffusion=dt, max_time=end - dt / 2)
        if clock:
            clocks["dt_" + clock] = dt
    if substeps:
        phenotype["intracellular_chemistry"]["substeps"] = substeps
    model.validate()
    return model


def balances(folder, model):
    """Cumulative amounts for the closed, glycolysis-only fixture. Account for every physical exchange."""
    s = model.settings
    cell = s["cell_definitions"][0]
    p = cell["phenotype"]
    production = p["protein_synthesis"]
    growth = production["solid_growth"]
    stoich = p["metabolism"]["glycolysis"]
    atp = p["metabolism"]["atp"]
    if atp["oxygen"] != "oxygen" or (s["buffer_model"]["acid_field"] != stoich["acid"]):
        raise ValueError("Expected glycolytic glucose, acid and oxygen controls")
    timeline = frames(folder)
    first = next(timeline)
    opening = first.well_material_fmol()
    dt = float(s["overall"]["dt_diffusion"])
    flux = liquid_receipts(folder / "native/medium_events.csv", model, first) if s["well_fluid"]["events"] else {}
    volume = float(first.cell_column("total_volume").sum(dtype=float))
    for frame in timeline:
        m = frame.well_material_fmol()
        bath = dict(m["field"])
        for (step, name), (_, before, after) in flux.items():
            if step < round(frame.simulation_time / dt):
                bath[name] -= after - before
        if bath["oxygen"] or opening["field"]["oxygen"]:
            raise ValueError("Oxygen must stay zero for this glycolytic budget")
        consumed = opening["field"][stoich["glucose"]] - bath[stoich["glucose"]]
        released = bath[stoich["lactate"]] - opening["field"][stoich["lactate"]]
        acid = bath[stoich["acid"]] - opening["field"][stoich["acid"]]

        def extent(name):
            return m["reaction_extent"]["chemical_extent_" + cell["name"] + "." + name]

        def delta(name):
            k = "chemical_pool_" + name
            return m["intracellular"][k] - opening["intracellular"][k]

        residues = cost = solid = 0.
        for protein in production["proteins"]:
            made = extent("synthesize_" + protein["name"])
            cost += made * protein["energy_per_protein"]
            residues += made * protein["residues_per_protein"]
            if protein["name"] in growth["proteins"]:
                solid += made * protein["residues_per_protein"] * growth["solid_um3_per_fmol_residue"]
        change = float(frame.cell_column("total_volume").sum(dtype=float)) - volume
        pending = float(frame.cell_column("pending_protein_solid").sum(dtype=float))
        recharged = extent("atp_recharged")
        maintenance = extent("maintenance_paid")
        charge = delta(production["energy_pool"])
        yield dict(time_min=frame.simulation_time, cells=frame.cell_count,
                   glucose_uptake_fmol=consumed, lactate_fmol=released, acid_fmol=acid,
                   acid_mM=frame.substrate(stoich["acid"]).item(),
                   pH=frame.cell_column("extracellular_ph")[0], speed_um_min=frame.cell_column("migration_speed")[0],
                   recharged_fmol=recharged, maintenance_fmol=maintenance,
                   unmet_fmol=extent("maintenance_unmet"), atp_fmol=charge,
                   residue_fmol=residues, volume_growth_um3=change,
                   lactate_error_fmol=consumed * stoich["lactate_per_glucose"] - released,
                   acid_error_fmol=acid - released * stoich["acid_per_lactate"],
                   production_error_fmol=released * atp["glycolytic_atp_per_lactate"] - recharged - extent("atp_unused"),
                   carrier_error_fmol=charge + delta(production["spent_energy_pool"]),
                   energy_error_fmol=recharged - maintenance - cost - charge,
                   residue_error_fmol=residues + delta(production["amino_acid_pool"]),
                   growth_error_um3=change + pending - solid)


def variants(data):
    yield "refed", {}
    yield "single", dict(single=True)
    yield "scarce", dict(feed=False)
    yield "empty", dict(feed=False, empty=True)
    yield "supplied", dict(supplied=True, feed=False)
    yield "no-protein", dict(make_protein=False)
    yield "strong", dict(stronger=True)
    yield "no-rule", dict(rule=False)
    yield "strong-no-rule", dict(stronger=True, rule=False)
    for dt in data["refine_dt_min"]:
        for clock in (None, "phenotype", "mechanics"):
            yield f"{clock or 'diffusion'}-{dt}", dict(dt=dt, clock=clock)
    for n in data["chemistry_substeps"]:
        yield f"substeps-{n}", dict(substeps=n)


def run(output, executable, config=CONFIG, capacity=32):
    data = read_input(config)
    summary = []
    output.mkdir(parents=True)
    for name, options in variants(data):
        folder = output / name
        model = consumers(data, **options)
        run_case(folder, executable, model, capacity)
        trace = list(balances(folder, model))
        write_rows(folder / "balances.csv", trace)
        entries = [float(x["time"]) for x in events(folder, "cell_fate.csv")
                   if x["event"] == "phase_change" and x["phase_index"] == "1"]
        divisions = [float(x["time"]) for x in events(folder, "lineage.csv") if x["event"] == "division"]
        maxima = {"max_abs_" + k: max(abs(r[k]) for r in trace) for k in trace[0] if "_error_" in k}
        summary.append(dict(arm=name, first_entry_min=min(entries, default=None), divisions=len(divisions),
                            first_division_min=min(divisions, default=None), **trace[-1], **maxima))
    write_rows(output / "comparison.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=32)
    run(**vars(parser.parse_args()))
