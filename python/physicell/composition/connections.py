"""Describe the configured reaction graph without inferring observed activity."""

from math import log


def production_terms(synthesis, proteins):
    """Emit the three ordered passes used by append_protein_reactions."""
    for p in proteins:
        energy = p["energy_per_protein"]
        yield dict(name="synthesize_" + p["name"], generated_by=p["name"], law="constant",
                   rate=p["synthesis_fmol_per_min"], priority=p.get("priority", 0),
                   reactants={synthesis["amino_acid_pool"]: p["residues_per_protein"],
                              synthesis["energy_pool"]: energy},
                   products={p.get("immature_pool", p["name"]): 1, synthesis["spent_energy_pool"]: energy},
                   **{k: p[k] for k in ("phase", "generation", "regulators") if k in p})
    for p in proteins:
        if p.get("immature_pool") is not None:
            yield dict(name="mature_" + p["name"], generated_by=p["name"], law="first_order",
                       rate=p["maturation_per_min"], driver=p["immature_pool"],
                       reactants={p["immature_pool"]: 1}, products={p["name"]: 1})
    for p in proteins:
        if p.get("half_life_min") is not None:
            amount = float(p["residues_per_protein"]) * float(p.get("recycling_fraction", 0))
            yield dict(name="degrade_" + p["name"], generated_by=p["name"], law="first_order",
                       rate=log(2) / float(p["half_life_min"]), driver=p["name"], reactants={p["name"]: 1},
                       regulators=p.get("turnover_regulators", ()),
                       products={synthesis["amino_acid_pool"]: amount} if amount else {})


def connections(cell, reactions, offset, recorded, selected):
    consumers, producers, rows = {}, {}, []
    for index, reaction in enumerate(reactions, offset):
        label = reaction["name"]
        inputs = dict.fromkeys(reaction.get("reactants", {}))
        for key in ("driver", "inhibitor", "catalyst"):
            if reaction.get(key):
                inputs[reaction[key]] = None
        for regulator in reaction.get("regulators", ()):
            if regulator["source"] == "species":
                inputs[regulator["name"]] = None
        for name in inputs:
            consumers.setdefault(name, []).append(label)
        for name in reaction.get("products", {}):
            producers.setdefault(name, []).append(label)
        outputs = []
        if recorded:
            for prefix in ("chemical_rate_", "chemical_extent_"):
                column = f"{prefix}{cell}.{label}"
                if selected is None or column in selected:
                    outputs.append(column)
        rows.append(dict(index=index, reaction=reaction, per_cell_flux_columns=outputs,
                         enabled_by_rate=float(reaction.get("rate", 0)) > 0))
    return consumers, producers, rows
