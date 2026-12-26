"""Compose local, generated records. Native preparation resolves inheritance."""

from copy import deepcopy

import physicell_api as api

from .messages import _text
from .model import Model


def _require(records, name, field="name"):
    name = _text(name)
    if not name:
        raise ValueError(f"Missing {field}")
    matches = [item for item in records or () if _text(getattr(item, field)) == name]
    if not matches:
        raise ValueError(f"Missing {field} {name!r}")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous {field} {name!r}")
    return matches[0]


def _root(model: Model | api.Model) -> api.Model:
    return model.to_object() if isinstance(model, Model) else model


def require_cell(model: Model | api.Model, name: str) -> api.CellDefinition:
    return _require(_root(model).cellDefinitions, name)


def require_substrate(model: Model | api.Model, name: str) -> api.Substrate:
    setup = _root(model).microenvironmentSetup
    return _require(setup.substrates if setup else None, name)


def _local(cell, field):
    block = getattr(cell.phenotype, field, None)
    if block is None:
        raise ValueError(f"Copy the inherited {field} or assign a replacement before editing")
    return block


def require_species(
    cell: api.CellDefinition, name: str, *, compartment=None, inventory=None
) -> api.IntracellularSpecies:
    """Optionally require the effective compartment and exact inventory mapping."""
    species = _require(_local(cell, "intracellularChemistry").species, name)
    scope = "cell" if species.compartment is None else _text(species.compartment)
    if compartment is not None and scope != compartment:
        raise ValueError(f"Incompatible compartment for {name!r}")
    if inventory is not None:
        terms = species.inventory or []
        actual = {_text(term.key): term.value for term in terms}
        if len(actual) != len(terms) or actual != inventory:
            raise ValueError(f"Incompatible inventory for {name!r}")
    return species


def require_reaction(cell: api.CellDefinition, name: str) -> api.IntracellularReaction:
    return _require(_local(cell, "intracellularChemistry").reactions, name)


def add_named(records, record):
    """Append an independent copy to an initialized generated list."""
    name = _text(record.name)
    if not name or any(_text(item.name) == name for item in records):
        raise ValueError(f"Missing or duplicate name {name!r}")
    if records and type(records[0]) is not type(record):
        raise TypeError("Addition must have the same generated type")
    records.append(deepcopy(record))


def replace_named(records, record):
    """Replace exactly one matching record in place, preserving order."""
    previous = _require(records, _text(record.name))
    if type(previous) is not type(record):
        raise TypeError("Replacement must have the same generated type")
    records[records.index(previous)] = deepcopy(record)


def extend_chemistry(model, cell, *, species=(), reactions=()):
    """Append a fragment atomically. Declare shared species once and require them elsewhere."""
    network = _local(cell, "intracellularChemistry")
    pools = list(network.species or ())
    steps = list(network.reactions or ())
    for pool in species:
        if pool.substrate:
            name = _text(pool.substrate)
            require_substrate(model, name)
            _require(_local(cell, "metabolism").membrane, name, "substrate")
        add_named(pools, pool)
    for reaction in reactions:
        for terms in (reaction.reactants, reaction.products):
            for term in terms or ():
                _require(pools, _text(term.key))
        for name in (reaction.driver, reaction.catalyst, reaction.inhibitor):
            if name:
                _require(pools, _text(name))
        for regulator in reaction.regulators or ():
            if _text(regulator.source) == "species":
                _require(pools, _text(regulator.name))
            elif _text(regulator.source) == "substrate":
                require_substrate(model, _text(regulator.name))
        add_named(steps, reaction)
    network.species, network.reactions = pools, steps


def add_conversion(model, cell, conversion: api.Conversion):
    """Require local uptake and an unclaimed release field."""
    metabolism = _local(cell, "metabolism")
    source, product = _text(conversion.substrate), _text(conversion.product)
    if source == product:
        raise ValueError("Conversion requires distinct substrate and product")
    require_substrate(model, source)
    require_substrate(model, product)
    _require(metabolism.uptake, source, "substrate")
    products = [_text(item.product) for item in metabolism.conversions or ()]
    if metabolism.oxidation:
        products.append(_text(metabolism.oxidation.product))
    if metabolism.glycolysis:
        products.extend((_text(metabolism.glycolysis.lactate), _text(metabolism.glycolysis.acid)))
    if product in products:
        raise ValueError(f"Duplicate release product {product!r}")
    metabolism.conversions = [*(metabolism.conversions or ()), deepcopy(conversion)]
