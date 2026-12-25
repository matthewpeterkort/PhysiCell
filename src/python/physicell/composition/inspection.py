"""Explain the input to native packing without storing a per-step execution log."""

from ..biology import _read_bool
from ..protein import effective_cell_definitions
from .connections import connections, production_terms


def inspect_model(settings, *, capacity, precision):
    if type(capacity) is not int or capacity <= 0 or precision not in ("fp32", "fp64"):
        raise ValueError("Supply a positive cell capacity and fp32 or fp64")
    size = 4 if precision == "fp32" else 8
    selection = settings.get("save", {}).get("full_data", {}).get("flux_columns")
    selected = None if selection is None else set(selection)
    columns = {}
    profiles = {}
    max_width = flux_width = reaction_offset = 0
    for cell in effective_cell_definitions(settings):
        phenotype = cell.get("phenotype", {})
        network = phenotype.get("intracellular_chemistry", {})
        synthesis = phenotype.get("protein_synthesis", {})
        coupling = phenotype.get("metabolism", {}).get("atp", {}).get("coupling")
        proteins = sorted(synthesis.get("proteins", ()), key=lambda p: int(p.get("priority", 0)))
        pools = {}
        for index, item in enumerate(network.get("species", ())):
            name = item["name"]
            binding = ({"membrane": item["substrate"]} if "substrate" in item
                       else {"column": columns.setdefault(name, len(columns))})
            pools[name] = dict(local=index, compartment=item.get("compartment", "cell"), **binding)
        terms = list(production_terms(synthesis, proteins))
        generated = [term["name"] for term in terms]
        reactions = network.get("reactions", ())
        counted = bool(network.get("gene_expression") or any(p.get("counting") is not None for p in proteins)
                       or network.get("intrinsic_apoptosis", {}).get("pore_counting") == "stochastic")
        forks = network.get("replication", {}).get("forks", {})
        width = (3 * len(pools) + (len(reactions) + len(generated)) * (2 if counted else 1)
                 + len(forks.get("additional_nucleotides_per_bp", {})))
        max_width = max(max_width, width)
        recorded = _read_bool("record_fluxes", network.get("record_fluxes", False))
        consumers, producers, links = connections(cell["name"], [*reactions, *terms],
                                                  reaction_offset, recorded, selected)
        reaction_count = len(reactions) + len(generated)
        channels = [r["name"] for r in reactions] + generated if recorded else []
        if recorded and (proteins or coupling):
            channels.extend(("atp_recharged", "atp_unused", "maintenance_paid", "maintenance_unmet",
                             "translation_capacity"))
        fluxes = len(channels)
        profiles[cell["name"]] = {
            "allocation": "redistribute" if proteins or coupling or counted else "proportional",
            "pools": pools, "consumers": consumers, "producers": producers, "connections": links,
            "reactions": [r["name"] for r in reactions],
            "generated": generated, "substeps": int(network.get("substeps", 1)), "workspace_scalars": width,
            "reaction_range": [reaction_offset, reaction_offset + reaction_count],
            "recorded_fluxes": fluxes, "flux_channels": channels,
        }
        flux_width += fluxes
        reaction_offset += reaction_count
    flux_scalars = 2 * flux_width if selection is None else len(selection)
    return {
        "fields": [f["name"] for f in settings.get("microenvironment_setup", {}).get("substrates", ())],
        "profiles": profiles, "precision": precision, "capacity": capacity,
        "shared_pool_columns": len(columns),
        "max_internal_pools_per_profile": max((sum("column" in item for item in p["pools"].values())
                                               for p in profiles.values()), default=0),
        "estimated_pool_bytes": len(columns) * capacity * size,
        "estimated_flux_bytes": 2 * flux_width * capacity * size,
        "flux_snapshot_bytes_per_cell": flux_scalars * size,
        "chemistry_snapshot_bytes_per_cell": (len(columns) + flux_scalars) * size,
        "largest_workspace_bytes_per_row": max_width * size,
    }


def validate_flux_columns(settings):
    columns = settings["save"]["full_data"]["flux_columns"]
    if (not isinstance(columns, (tuple, list))
            or any(not isinstance(n, str) or not n.startswith(("chemical_rate_", "chemical_extent_")) for n in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("flux_columns requires distinct rate or extent columns")
    if columns:
        profiles = inspect_model(settings, capacity=1, precision="fp32")["profiles"]
        available = {f"{name}.{channel}" for name, profile in profiles.items() for channel in profile["flux_channels"]}
        for col in columns:
            if col.split("_", 2)[2] not in available:
                raise ValueError(f"Unknown or unrecorded flux column {col}")
