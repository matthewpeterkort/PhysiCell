"""Close a material budget from native inventories, exchange receipts and measured boundary fluxes."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict

from .assay import _enabled


def inventory_weights(model, inventories):
    """Map each conserved moiety once, including aliases, DNA binding and recorded boundary losses."""
    result = {}
    for field, moiety in inventories.items():
        pools, sinks = {}, {}
        for definition in model.settings["cell_definitions"]:
            phenotype = definition["phenotype"]
            chemistry = phenotype.get("intracellular_chemistry", {})
            molecules = {}
            for item in chemistry.get("species", ()):
                weight = float(item.get("inventory", {}).get(moiety, 0))
                molecules[item["name"]] = weight
                if "substrate" in item:
                    label = "membrane_" + item["substrate"]
                    if (field == item["substrate"] and weight != 1) or (weight and item["substrate"] != field):
                        raise ValueError(f"Wrong membrane inventory for {field}")
                else:
                    label = "chemical_pool_" + item["name"]
                if pools.setdefault(label, weight) != weight:
                    raise ValueError(f"{label} has conflicting inventories across cell types")
            for transport in phenotype.get("metabolism", {}).get("membrane", ()):
                if transport["substrate"] == field:
                    if not _enabled(transport.get("transport_only", False)):
                        raise ValueError("Inventoried compounds require explicit chemical consumption")
                    pools["membrane_" + field] = 1
            if replication := chemistry.get("replication"):
                for role in ("nucleotide", "analog"):
                    if role in replication:
                        label = "dna_" + role
                        weight = molecules[replication[role]]
                        if pools.setdefault(label, weight) != weight:
                            raise ValueError(f"Inconsistent binding inventory for {label}")
            for reaction in chemistry.get("reactions", ()):
                def amount(side):
                    return sum(molecules[k] * float(v) for k, v in reaction.get(side, {}).items())

                sink = amount("reactants") - amount("products")
                if not math.isclose(sink, 0, abs_tol=1e-12):
                    if not _enabled(reaction.get("external", False)) or not _enabled(chemistry.get("record_fluxes", False)):
                        raise ValueError(f"Unrecorded external inventory change in {reaction['name']}")
                    sinks[f"chemical_extent_{definition['name']}.{reaction['name']}"] = sink
        result[field] = ({name: weight for name, weight in pools.items() if weight}, sinks)
    return result


def _inserted_material(model, weights):
    types = {d["name"]: d["phenotype"] for d in model.settings["cell_definitions"]}
    for insertion in model.settings.get("cell_insertions", ()):
        amounts = Counter()
        with (model.input_root / insertion["positions"]).open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                phenotype = types[row["type"]]
                chemistry = phenotype.get("intracellular_chemistry", {})
                aliases = {}
                for species in chemistry.get("species", ()):
                    value = row.get("pool_fmol." + species["name"])
                    if "substrate" in species:
                        aliases[species["substrate"]] = value
                    else:
                        amounts["chemical_pool_" + species["name"]] += float(value or species.get("initial_fmol", 0))
                for exchange in phenotype.get("metabolism", {}).get("membrane", ()):
                    field = exchange["substrate"]
                    value = aliases.get(field)
                    if not value and float(exchange.get("initial_concentration", 0)):
                        value = float(exchange["initial_concentration"]) * 1e-3 * float(phenotype["volume"]["total"])
                    amounts["membrane_" + field] += float(value or 0)
                for role in ("nucleotide", "analog"):
                    amounts["dna_" + role] += float(row.get(f"dna_{role}_fmol") or 0)
        for name, (columns, _) in weights.items():
            yield float(insertion["time"]), name, sum(amounts[k] * w for k, w in columns.items())


class BathLedger:
    def __init__(self, study, case):
        self.volume = case.volume_ml
        self.weights = inventory_weights(case.model, study.inventories)
        self.exchanges = {}
        for exchange in study.protocol.exchanges:
            fresh = {k: case.well.doses_nM[k] if v == "dose" else v for k, v in exchange.fresh_nM.items()}
            self.exchanges[exchange.time_min] = exchange.fraction, fresh
        self.expected_cursor = 0
        self.start = {}
        self.added, self.discarded = Counter(), Counter()
        self.insertions = tuple(_inserted_material(case.model, self.weights))
        self.ledger, self.receipts = [], []
        self.samples = defaultdict(dict)

    def sample(self, frame, t):
        if frame.metadata.get("medium_changes_applied", 0) != self.expected_cursor:
            raise ValueError(f"Native medium exchange receipt does not match protocol at {t:g} min")
        mesh = frame.mesh
        represented = mesh.voxel_volume * math.prod(map(len, mesh.coordinates)) / 1e12
        if not math.isclose(represented, self.volume, rel_tol=2e-6):
            raise ValueError(f"Mesh represents {represented:g} mL instead of {self.volume:g} mL")
        material = frame.well_material_fmol()
        for field, (weights, sinks) in self.weights.items():
            bath = material["field"][field]
            intracellular = material["intracellular"]
            removed = material["removed"]
            cells = sum(intracellular.get(k, 0) * w for k, w in weights.items())
            lost = sum(removed.get(k, 0) * w for k, w in weights.items())
            cleared = sum((material["reaction_extent"].get(k, 0) + removed.get(k, 0)) * w for k, w in sinks.items())
            inserted = sum(amount for at, name, amount in self.insertions if name == field and at < t)
            initial = self.start.setdefault(field, bath + cells + lost + cleared)
            residual = bath + cells + lost + cleared + self.discarded[field] - initial - self.added[field] - inserted
            self.ledger.append({"time_min": t, "substrate": field, "initial_fmol": initial,
                "added_fmol": self.added[field], "inserted_fmol": inserted, "discarded_fmol": self.discarded[field],
                "bath_fmol": bath, "cellular_fmol": cells, "removed_fmol": lost, "net_clearance_fmol": cleared,
                "residual_fmol": residual, "concentration_nM": bath / (1000 * self.volume)})
            self.samples[t][field + "_nM"] = self.ledger[-1]["concentration_nM"]
        if t in self.exchanges:
            fraction, fresh = self.exchanges[t]
            self.expected_cursor += len(fresh)
            for field, dose in fresh.items():
                incoming = fraction * 1000 * self.volume * dose
                outgoing = fraction * material["field"][field]
                self.added[field] += incoming
                self.discarded[field] += outgoing
                self.receipts.append({"time_min": t, "substrate": field, "replacement_fraction": fraction,
                                      "before_fmol": material["field"][field], "incoming_fmol": incoming,
                                      "discarded_fmol": outgoing, "retained_fmol": material["field"][field] - outgoing,
                                      "expected_cursor": self.expected_cursor})
        return material
