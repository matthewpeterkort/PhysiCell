"""Close a material budget from native inventories, exchange receipts and measured boundary fluxes."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter, defaultdict

from .assay import _enabled
from .extracellular import ExtracellularInventory
from .fluid import WellFluid, liquid_receipts
from .plating import CellPlate
from .protein import effective_cell_definitions

_ATP_DIAGNOSTICS = (
    "atp_recharged", "atp_unused", "maintenance_paid", "maintenance_unmet", "translation_capacity",
)


def _protein_program(definition):
    phenotype = definition["phenotype"]
    chemistry = phenotype.get("intracellular_chemistry", {})
    synthesis = phenotype.get("protein_synthesis")
    if synthesis is not None and not synthesis.get("proteins"):
        synthesis = None
    metabolism = phenotype.get("metabolism", {})
    atp = metabolism.get("atp", {})
    coupling = atp.get("coupling") if isinstance(atp, dict) else None
    if synthesis is None and coupling is None:
        return None

    cell_type = definition["name"]
    species = {item["name"]: item for item in chemistry.get("species", ())}
    reactions = {item["name"]: item for item in chemistry.get("reactions", ())}
    proteins = []
    if synthesis is not None:
        if not _enabled(chemistry.get("record_fluxes", False)):
            raise ValueError(f"Protein material audit for {cell_type} requires intracellular_chemistry.record_fluxes")
        if synthesis.get("amino_acid_pool") not in species:
            raise ValueError(f"Protein material audit for {cell_type} cannot resolve amino_acid_pool")
        for protein in synthesis.get("proteins", ()):
            name = protein["name"]
            if name not in species:
                raise ValueError(f"Protein material audit for {cell_type}.{name} cannot resolve its protein pool")
            length = float(protein["residues_per_protein"])
            if not math.isfinite(length) or length <= 0:
                raise ValueError(f"Protein material audit for {cell_type}.{name} has invalid residues_per_protein")
            immature = protein.get("immature_pool")
            if immature is not None and immature not in species:
                raise ValueError(f"Protein material audit for {cell_type}.{name} cannot resolve immature_pool {immature}")
            listed = protein.get("degradation_reactions", ())
            if isinstance(listed, str) or len(set(listed)) != len(listed):
                raise ValueError(f"Protein material audit for {cell_type}.{name} requires unique degradation_reactions names")
            needs_recycling = "half_life_min" in protein or bool(listed)
            if needs_recycling and "recycling_fraction" not in protein:
                raise ValueError(f"Protein material audit for {cell_type}.{name} requires recycling_fraction for turnover")
            recycling = float(protein["recycling_fraction"]) if "recycling_fraction" in protein else None
            if recycling is not None and not (math.isfinite(recycling) and 0 <= recycling <= 1):
                raise ValueError(f"Protein material audit for {cell_type}.{name} has invalid recycling_fraction")
            for reaction_name in listed:
                reaction = reactions.get(reaction_name)
                if reaction is None or reaction.get("law") != "first_order":
                    raise ValueError(f"Protein material audit for {cell_type}.{name} requires existing first_order reaction {reaction_name}")
            proteins.append({**protein, "length": length, "recycling": recycling,
                             "degradation_reactions": tuple(listed)})

    energy_pool = (synthesis or {}).get("energy_pool")
    spent_pool = (synthesis or {}).get("spent_energy_pool")
    if coupling is not None:
        if not isinstance(coupling, dict):
            raise ValueError(f"ATP coupling for {cell_type} must be a resolved mapping")
        coupled_energy = coupling.get("energy_pool")
        coupled_spent = coupling.get("spent_energy_pool")
        if energy_pool is not None and energy_pool != coupled_energy:
            raise ValueError(f"Protein material audit for {cell_type} has mismatched energy_pool")
        if spent_pool is not None and spent_pool != coupled_spent:
            raise ValueError(f"Protein material audit for {cell_type} has mismatched spent_energy_pool")
        energy_pool, spent_pool = coupled_energy, coupled_spent
        if not _enabled(chemistry.get("record_fluxes", False)):
            raise ValueError(f"ATP material audit for {cell_type} requires intracellular_chemistry.record_fluxes")
    if energy_pool is not None or spent_pool is not None:
        if not energy_pool or not spent_pool or energy_pool == spent_pool:
            raise ValueError(f"ATP material audit for {cell_type} requires distinct energy_pool and spent_energy_pool")
        if energy_pool not in species or spent_pool not in species:
            raise ValueError(f"ATP material audit for {cell_type} cannot resolve ATP carrier pools")
        energy_inventory = species[energy_pool].get("inventory", {})
        spent_inventory = species[spent_pool].get("inventory", {})
        if energy_inventory != spent_inventory:
            raise ValueError(f"ATP material audit for {cell_type} requires matching carrier inventories")
    return {"cell_type": cell_type, "chemistry": chemistry, "species": species, "reactions": reactions,
            "synthesis": synthesis, "proteins": tuple(proteins), "coupling": coupling,
            "amino_acid_pool": (synthesis or {}).get("amino_acid_pool"),
            "energy_pool": energy_pool, "spent_energy_pool": spent_pool}


def _protein_programs(model):
    return {definition["name"]: program for definition in effective_cell_definitions(model.settings)
            if (program := _protein_program(definition)) is not None}


def _protein_tag_counts(item, program):
    """Return protein identity copies in a pool, including the planned free-pool shorthand."""
    tags = {name: float(value) for name, value in item.get("inventory", {}).items()}
    for protein in program["proteins"]:
        name = protein["name"]
        if item["name"] in {name, protein.get("immature_pool")} and name not in tags:
            tags[name] = 1.0
    return tags


def _degradation_reactions(program):
    result = {}
    for protein in program["proteins"]:
        for name in protein["degradation_reactions"]:
            if name in result:
                raise ValueError(f"Protein material audit for {program['cell_type']} assigns degradation reaction {name} to multiple proteins")
            result[name] = protein
    return result


def _validate_degradation_tags(program, reaction_name, protein):
    reaction = program["reactions"][reaction_name]
    target = protein["name"]
    tags = {}
    for name, item in program["species"].items():
        tags[name] = _protein_tag_counts(item, program)
    all_tags = {tag for species_tags in tags.values() for tag in species_tags}
    delta = {tag: 0.0 for tag in all_tags}
    for side, sign in (("reactants", -1.0), ("products", 1.0)):
        for name, coefficient in reaction.get(side, {}).items():
            if name not in tags:
                raise ValueError(f"Protein material audit for {program['cell_type']}.{reaction_name} references unknown pool {name}")
            for tag, copies in tags[name].items():
                delta[tag] += sign * float(coefficient) * copies
    for tag, value in delta.items():
        expected = -1.0 if tag == target else 0.0
        if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Protein material audit for {program['cell_type']}.{reaction_name} must lose one {target} and balance partner tag {tag}")


def _extent(material, cell_type, name):
    label = f"chemical_extent_{cell_type}.{name}"
    extents = material["reaction_extent"]
    removed = material["removed"]
    if label not in extents and label not in removed:
        raise ValueError(f"Material audit requires recorded extent {label}")
    value = float(extents.get(label, 0)) + float(removed.get(label, 0))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Material audit found invalid cumulative extent {label}")
    return value


def _extracellular_weights(model, inventories):
    settings = model.settings.get("well_fluid")
    program = WellFluid.read(settings).chemistry if settings else None
    return {s: ExtracellularInventory.resolve(program, s, tag) for s, tag in inventories.items()}


def inventory_weights(model, inventories):
    """Map each conserved moiety once, including aliases, DNA binding and recorded boundary losses."""
    result = {}
    programs = _protein_programs(model)
    degradation = {name: _degradation_reactions(program) for name, program in programs.items()}
    for cell_type, by_reaction in degradation.items():
        for reaction_name, protein in by_reaction.items():
            _validate_degradation_tags(programs[cell_type], reaction_name, protein)
    bath = _extracellular_weights(model, inventories)
    for field, moiety in inventories.items():
        mobile = bath[field].mobile
        pools, sinks = {}, {}
        for definition in effective_cell_definitions(model.settings):
            phenotype = definition["phenotype"]
            chemistry = phenotype.get("intracellular_chemistry", {})
            program = programs.get(definition["name"])
            residue_inventory = program is not None and moiety == "residues"
            molecules = {}
            for item in chemistry.get("species", ()):
                weight = float(item.get("inventory", {}).get(moiety, 0))
                if residue_inventory:
                    if item["name"] == program["amino_acid_pool"]:
                        weight = 1.0
                    else:
                        weight += sum(program_protein["length"] * copies for tag, copies in
                                      _protein_tag_counts(item, program).items()
                                      for program_protein in program["proteins"] if tag == program_protein["name"])
                molecules[item["name"]] = weight
                if "substrate" in item:
                    label = "membrane_" + item["substrate"]
                    is_residue_pool = residue_inventory and item["name"] == program["amino_acid_pool"]
                    if weight != mobile.get(item["substrate"], 0) and not (is_residue_pool and item["substrate"] == field):
                        raise ValueError(f"Wrong membrane inventory for {field}")
                else:
                    label = "chemical_pool_" + item["name"]
                if pools.setdefault(label, weight) != weight:
                    raise ValueError(f"{label} has conflicting inventories across cell types")
            for transport in phenotype.get("metabolism", {}).get("membrane", ()):
                if transport["substrate"] in mobile:
                    if not _enabled(transport.get("transport_only", False)):
                        raise ValueError("Inventoried compounds require explicit chemical consumption")
                    pools["membrane_" + transport["substrate"]] = mobile[transport["substrate"]]
            if replication := chemistry.get("replication"):
                # Both primary and analog sites advance the same length of DNA.
                # Their bound amounts already follow division, insertion and removal.
                forks = replication.get("forks", {})
                additional = sum(
                    molecules[name] * float(per_bp) / float(forks["nucleotides_per_bp"])
                    for name, per_bp in forks.get("additional_nucleotides_per_bp", {}).items()
                )
                for role in ("nucleotide", "analog"):
                    if role in replication:
                        label = "dna_" + role
                        weight = molecules[replication[role]] + additional
                        if pools.setdefault(label, weight) != weight:
                            raise ValueError(f"Inconsistent binding inventory for {label}")
            for reaction in chemistry.get("reactions", ()):
                type_degradation = degradation.get(definition["name"], {})
                def amount(side):
                    return sum(molecules[k] * float(v) for k, v in reaction.get(side, {}).items())

                sink = amount("reactants") - amount("products")
                if residue_inventory and reaction["name"] in type_degradation:
                    protein = type_degradation[reaction["name"]]
                    sink = protein["length"] * (1 - protein["recycling"])
                if not math.isclose(sink, 0, abs_tol=1e-12):
                    designated_degradation = reaction["name"] in type_degradation
                    if not designated_degradation and (
                        not _enabled(reaction.get("external", False)) or
                        not _enabled(chemistry.get("record_fluxes", False))
                    ):
                        raise ValueError(f"Unrecorded external inventory change in {reaction['name']}")
                    sinks[f"chemical_extent_{definition['name']}.{reaction['name']}"] = sink
            if residue_inventory:
                for protein in program["proteins"]:
                    if "half_life_min" in protein:
                        label = f"chemical_extent_{definition['name']}.degrade_{protein['name']}"
                        sinks[label] = protein["length"] * (1 - protein["recycling"])
        result[field] = ({name: weight for name, weight in pools.items() if weight}, sinks)
    return result


def _inserted_material(model, weights):
    types = {d["name"]: d["phenotype"] for d in effective_cell_definitions(model.settings)}
    for insertion in model.settings.get("cell_insertions", ()):
        amounts = Counter()
        if "positions" in insertion:
            source = (model.input_root / insertion["positions"]).open(newline="", encoding="utf-8-sig")
        else:
            plate = CellPlate(cells=insertion["cells"], defaults=insertion.get("defaults", {}))
            source = io.StringIO(plate.csv_text())
        with source as stream:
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
                        volume = float(row.get("volume") or phenotype["volume"]["total"])
                        value = float(exchange["initial_concentration"]) * 1e-3 * volume
                    amounts["membrane_" + field] += float(value or 0)
                for role in ("nucleotide", "analog"):
                    amounts["dna_" + role] += float(row.get(f"dna_{role}_fmol") or 0)
        for name, (columns, _) in weights.items():
            yield float(insertion["time"]), name, sum(amounts[k] * w for k, w in columns.items())


def medium_receipts(path, model, frame):
    """Check native pre-transport reductions against the resolved schedule, including zero net changes."""
    if "well_fluid" in model.settings:
        return liquid_receipts(path, model, frame)
    fields = frame.substrates
    mesh = frame.mesh
    voxels = math.prod(map(len, mesh.coordinates))
    dt = float(model.settings["overall"]["dt_diffusion"])
    expected = {(round(float(e["time"]) / dt), e["substrate"]): e
                for e in model.settings.get("medium_schedule", ())}
    checked = {}
    scales = {"mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6, "nM": 1e-9}
    previous = -1
    with path.open(newline="", encoding="utf-8") as stream:
        for number, row in enumerate(csv.DictReader(stream), start=1):
            index = int(row["substrate_index"])
            time = float(row["time"])
            step = round(time / dt)
            if (int(row["sequence"]) != number or int(row["voxels"]) != voxels or not 0 <= index < len(fields)
                    or step < previous or abs(time / dt - step) > 1e-6):
                raise ValueError(f"Invalid medium receipt at event {number}")
            previous = step
            field = fields[index]
            event = expected.pop((step, field.name), None)
            if event is None or event.get("action", "replace") != row["action"]:
                raise ValueError(f"Unexpected medium receipt at {time:g} min for {field.name}")
            fraction = float(row["fraction"])
            before, after = float(row["before_sum"]), float(row["after_sum"])
            target = before
            if row["action"] == "replace":
                incoming = float(row["fresh_concentration"])
                if not math.isclose(incoming, float(event["concentration"]), rel_tol=2e-7):
                    raise ValueError(f"Wrong incoming concentration at event {number}")
                target = (1 - fraction) * before + voxels * fraction * incoming
            elif row["action"] != "return" or row["fresh_concentration"]:
                raise ValueError("Fixed-volume studies support replacement and conditioned sample return")
            if (not math.isclose(fraction, float(event["fraction"]), rel_tol=2e-7)
                    or not all(math.isfinite(x) and x >= 0 for x in (before, after))
                    or not math.isclose(after, target, rel_tol=5e-7)):
                raise ValueError(f"Medium balance failed at {time:g} min for {field.name}")
            scale = mesh.voxel_volume * scales[field.units]
            checked[step, field.name] = (number, before * scale, after * scale)
    if expected:
        raise ValueError(f"Missing medium receipt at {min(expected)}")
    return checked


class BathLedger:
    def __init__(self, study, case, *, commits=None):
        self.commits = commits
        self.dt = float(case.model.settings["overall"]["dt_diffusion"]) if commits is not None else None
        self.returns = set()
        self.volume = case.volume_ml
        self.programs = _protein_programs(case.model)
        self.weights = inventory_weights(case.model, study.inventories)
        self.bath_weights = _extracellular_weights(case.model, study.inventories)
        self.gases = getattr(study.protocol, "gas_transfer", ())
        self.gas_receipts = []
        if self.gases:
            self.depth_um = self.volume * 1e12 / study.protocol.area_um2
            self.end_min = study.protocol.end_min
        self.exchanges = {}
        for exchange in study.protocol.exchanges:
            fresh = {k: case.well.doses_nM[k] if v == "dose" else v for k, v in exchange.fresh_nM.items()}
            if exchange.action == "return":
                self.returns.add(exchange.time_min)
                fresh = {f["name"]: None for f in case.model.settings["microenvironment_setup"]["substrates"]}
            self.exchanges[exchange.time_min] = exchange.fraction, fresh
        self.liquid = {}
        self.pending_liquid = iter(())
        self.next_liquid = None
        self.surface_exchange = {}
        self.fluid = None
        if "well_fluid" in case.model.settings:
            program = WellFluid.read(case.model.settings["well_fluid"])
            self.fluid = program
            self.gases = ()
            self.surface_exchange = {g.substrate: 0 for g in program.surface_gases}
            self.dt = float(case.model.settings["overall"]["dt_diffusion"])
            self.liquid = {op.time: op for op in program.operations(self.dt)}
            self.pending_liquid = iter(self.liquid)
            self.next_liquid = next(self.pending_liquid, None)
            self.exchanges.clear()
        self.expected_cursor = 0
        self.start = {}
        self.added, self.discarded = Counter(), Counter()
        self.insertions = tuple(_inserted_material(case.model, self.weights))
        self.ledger, self.receipts = [], []
        self.protein_ledger = []
        self.samples = defaultdict(dict)

    def _protein_rows(self, material, t):
        if not self.programs:
            return
        totals = Counter()
        carrier_pools = set()
        first = len(self.protein_ledger)
        for program in self.programs.values():
            cell_type = program["cell_type"]
            chemistry = program["chemistry"]
            for diagnostic in _ATP_DIAGNOSTICS:
                totals[diagnostic] += _extent(material, cell_type, diagnostic)
            for protein in program["proteins"]:
                name = protein["name"]
                synth_name = f"synthesize_{name}"
                synth_extent = _extent(material, cell_type, synth_name)
                totals["atp_spent"] += synth_extent * float(protein["energy_per_protein"])
                if protein.get("immature_pool"):
                    maturation_name = f"mature_{name}"
                    _extent(material, cell_type, maturation_name)
                if "half_life_min" in protein:
                    _extent(material, cell_type, f"degrade_{name}")
            if program["energy_pool"]:
                carrier_pools.update("chemical_pool_" + program[key] for key in ("energy_pool", "spent_energy_pool"))
            energy_pool = program["energy_pool"]
            if energy_pool:
                for reaction in chemistry.get("reactions", ()):
                    spent = float(reaction.get("reactants", {}).get(energy_pool, 0)) - float(
                        reaction.get("products", {}).get(energy_pool, 0))
                    if spent > 0:
                        totals["atp_spent"] += spent * _extent(material, cell_type, reaction["name"])
            totals["atp_spent"] += _extent(material, cell_type, "maintenance_paid")

            for protein in program["proteins"]:
                cell_type = program["cell_type"]
                name = protein["name"]
                fluxes = [(f"synthesize_{name}", False)]
                if protein.get("immature_pool"):
                    fluxes.append((f"mature_{name}", False))
                if "half_life_min" in protein:
                    fluxes.append((f"degrade_{name}", True))
                fluxes.extend((reaction_name, True) for reaction_name in protein["degradation_reactions"])
                for flux_name, is_degradation in fluxes:
                    extent = _extent(material, cell_type, flux_name)
                    recovered = extent * protein["length"] * protein["recycling"] if is_degradation else 0.0
                    lost = extent * protein["length"] * (1 - protein["recycling"]) if is_degradation else 0.0
                    self.protein_ledger.append({
                        "time_min": t, "record_type": "protein_flux", "cell_type": cell_type,
                        "protein": name, "flux_name": f"{cell_type}.{flux_name}", "extent_fmol": extent,
                        "residues_recovered_fmol": recovered, "residues_lost_fmol": lost,
                        "carrier_fmol": None, "atp_spent_fmol": None,
                        "atp_recharged_fmol": None, "atp_unused_fmol": None,
                        "maintenance_paid_fmol": None, "maintenance_unmet_fmol": None,
                        "translation_capacity_fmol_residues": None,
                    })
        carrier = sum(material["intracellular"].get(name, 0) + material["removed"].get(name, 0)
                      for name in carrier_pools)
        at_time = self.protein_ledger[first:]
        self.protein_ledger.append({
            "time_min": t, "record_type": "well_diagnostics", "cell_type": "", "protein": "", "flux_name": "",
            "extent_fmol": None, "residues_recovered_fmol": sum(
                row["residues_recovered_fmol"] or 0 for row in at_time),
            "residues_lost_fmol": sum(row["residues_lost_fmol"] or 0 for row in at_time),
            "carrier_fmol": carrier, "atp_spent_fmol": totals["atp_spent"],
            "atp_recharged_fmol": totals["atp_recharged"], "atp_unused_fmol": totals["atp_unused"],
            "maintenance_paid_fmol": totals["maintenance_paid"], "maintenance_unmet_fmol": totals["maintenance_unmet"],
            "translation_capacity_fmol_residues": totals["translation_capacity"],
        })

    def _transfer(self, t, material):
        event = self.liquid[t]
        after = event.remaining(self.volume)
        fraction = event.withdraw_ml / self.volume
        self.expected_cursor += len(material["field"])
        for field, opening in material["field"].items():
            if event.withdrawal_mask is not None:
                if self.commits is None:
                    raise ValueError("A localized withdrawal requires track_medium receipts")
                removed = self.commits.withdrawn_fmol[round(t / self.dt), field]
            else:
                removed = fraction * opening
            added = removed if event.return_sample else event.fresh_mM.get(field, 0) * event.add_ml * 1e9
            self.added[field] += added
            self.discarded[field] += removed
            row = dict(time_min=t, substrate=field, replacement_fraction=fraction, before_fmol=opening,
                       incoming_fmol=added, discarded_fmol=removed, retained_fmol=opening - removed,
                       before_ml=self.volume, withdrawn_ml=event.withdraw_ml, evaporated_ml=event.evaporate_ml,
                       added_ml=event.withdraw_ml if event.return_sample else event.add_ml, after_ml=after,
                       action="return" if event.return_sample else "transfer", expected_cursor=self.expected_cursor)
            if self.commits is not None:
                sequence, before, committed = self.commits[round(t / self.dt), field]
                if not math.isclose(before, opening, rel_tol=2e-6):
                    raise ValueError(f"Native pre-transfer amount differs at {t:g} min for {field}")
                row.update(sequence=sequence, committed_fmol=committed)
            self.receipts.append(row)
        self.volume = after

    def sample(self, frame, t):
        # A timed infusion may span transport updates between images.
        while self.next_liquid is not None and self.next_liquid < t - 1e-7 * self.dt:
            if self.commits is None:
                raise ValueError("Unsampled liquid operations require track_medium receipts")
            step = round(self.next_liquid / self.dt)
            opening = {s.name: self.commits[step, s.name][1] for s in frame.substrates}
            self._transfer(self.next_liquid, {"field": opening})
            self.next_liquid = next(self.pending_liquid, None)
        if frame.metadata.get("medium_changes_applied", 0) != self.expected_cursor:
            raise ValueError(f"Native medium exchange receipt does not match protocol at {t:g} min")
        mesh = frame.mesh
        represented = mesh.voxel_volume * math.prod(map(len, mesh.coordinates)) / 1e12
        if not math.isclose(represented, self.volume, rel_tol=2e-6):
            raise ValueError(f"Mesh represents {represented:g} mL instead of {self.volume:g} mL")
        material = frame.well_material_fmol()
        if self.surface_exchange:
            net = frame.metadata["well_fluid"]["gas_net_fmol"]
            if net.keys() != self.surface_exchange.keys():
                raise ValueError("Native surface gas fields differ from the protocol")
            for name, amount in net.items():
                delta = amount - self.surface_exchange[name]
                self.added[name] += max(0, delta)
                self.discarded[name] += max(0, -delta)
                self.surface_exchange[name] = amount
                self.gas_receipts.append(dict(time_min=t, substrate=name, net_transfer_fmol=delta,
                                              cumulative_fmol=amount))
        for field, (weights, sinks) in self.weights.items():
            free = material["field"][field]
            external = self.bath_weights[field]
            bath = external.dissolved(material["field"])
            stationary = external.stationary(material)
            extracellular_loss = external.lost(material)
            incoming = external.dissolved(self.added)
            discarded = external.dissolved(self.discarded)
            intracellular = material["intracellular"]
            removed = material["removed"]
            cells = sum(intracellular.get(k, 0) * w for k, w in weights.items())
            lost = sum(removed.get(k, 0) * w for k, w in weights.items())
            cleared = sum((material["reaction_extent"].get(k, 0) + removed.get(k, 0)) * w for k, w in sinks.items())
            inserted = sum(amount for at, name, amount in self.insertions if name == field and at < t)
            accounted = bath + stationary + extracellular_loss + cells + lost + cleared
            initial = self.start.setdefault(field, accounted)
            residual = accounted + discarded - initial - incoming - inserted
            self.ledger.append({"time_min": t, "substrate": field, "initial_fmol": initial,
                "added_fmol": incoming, "inserted_fmol": inserted, "discarded_fmol": discarded,
                "bath_fmol": bath, "cellular_fmol": cells, "removed_fmol": lost, "net_clearance_fmol": cleared,
                "residual_fmol": residual, "concentration_nM": free / (1000 * self.volume)})
            if self.fluid and self.fluid.chemistry:
                self.ledger[-1].update(free_fmol=free, other_mobile_fmol=bath - free, plate_fmol=stationary,
                                       extracellular_loss_fmol=extracellular_loss)
            if self.fluid:
                if self.fluid.layers > 1:
                    profile = frame.substrate(field).reshape(self.fluid.layers, -1)
                    scale = {"nM": 1, "uM": 1e3, "µM": 1e3, "μM": 1e3, "mM": 1e6}
                    factor = scale[next(s.units for s in frame.substrates if s.name == field)]
                    weights = frame.liquid_columns()
                    def mean(layer):
                        return float(layer.mean(dtype=float) if weights is None else layer @ weights) * factor
                    self.ledger[-1].update(bottom_nM=mean(profile[0]), surface_nM=mean(profile[-1]))
                self.ledger[-1].update(volume_ml=self.volume, depth_um=frame.metadata["well_fluid"]["depth_um"])
            self.samples[t][field + "_nM"] = self.ledger[-1]["concentration_nM"]
        self._protein_rows(material, t)
        if self.next_liquid is not None and abs(t - self.next_liquid) <= 1e-7 * self.dt:
            self._transfer(self.next_liquid, material)
            self.next_liquid = next(self.pending_liquid, None)
        if t in self.exchanges:
            fraction, fresh = self.exchanges[t]
            self.expected_cursor += len(fresh)
            for field, dose in fresh.items():
                outgoing = fraction * material["field"][field]
                incoming = outgoing if t in self.returns else fraction * 1000 * self.volume * dose
                self.added[field] += incoming
                self.discarded[field] += outgoing
                self.receipts.append({"time_min": t, "substrate": field, "replacement_fraction": fraction,
                                      "before_fmol": material["field"][field], "incoming_fmol": incoming,
                                      "discarded_fmol": outgoing, "retained_fmol": material["field"][field] - outgoing,
                                      "expected_cursor": self.expected_cursor})
                if self.commits is not None:
                    sequence, before, after = self.commits[round(t / self.dt), field]
                    if not math.isclose(before, material["field"][field], rel_tol=2e-6):
                        raise ValueError(f"Native pre-exchange amount differs at {t:g} min for {field}")
                    self.receipts[-1].update(sequence=sequence, action="return" if t in self.returns else "replace",
                                             committed_fmol=after)
        for gas in self.gases:
            if (not gas.velocity_um_per_min or t >= self.end_min or
                    not math.isclose(t / gas.interval_min, round(t / gas.interval_min), rel_tol=0, abs_tol=1e-7)):
                continue
            field = gas.substrate
            before = material["field"][field]
            if t in self.exchanges:
                fraction, fresh = self.exchanges[t]
                before += fraction * (1000 * self.volume * fresh[field] - before)
            else:
                self.expected_cursor += 1
            delta = gas.fraction(self.depth_um) * (1000 * self.volume * gas.equilibrium_nM - before)
            self.added[field] += max(0, delta)
            self.discarded[field] += max(0, -delta)
            self.gas_receipts.append(dict(time_min=t, substrate=field, after_replacement_fmol=before,
                                          net_transfer_fmol=delta, after_transfer_fmol=before + delta))
        return material
