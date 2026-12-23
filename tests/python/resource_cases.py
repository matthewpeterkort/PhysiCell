"""Trace a finite glucose challenge through maintenance, protein, division and migration."""


from physicell import Model
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from resident_cases import ROOT
from well_cases import frames

HERE = ROOT / "examples/flat_well"
CONFIG = ROOT / "tests/fixtures/wells/recipes.yaml#resource-controls"


def consumers(data, *, feed=True, stronger=False, rule=True, make_protein=True):
    model = Model(settings=read_input(HERE / data["model"]), input_root=ROOT)
    s = model.settings
    if not feed:
        s["well_fluid"]["events"] = []
    if stronger:
        s["buffer_model"]["components"][0]["total_mM"] = data["strong_buffer_mM"]
    if not rule:
        del s["cell_rules"]
    if not make_protein:
        s["cell_definitions"][0]["phenotype"]["protein_synthesis"]["capacity_fmol_residues_per_min"] = 0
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
