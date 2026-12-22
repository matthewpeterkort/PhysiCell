"""Keep dose fixed and separate bath binding, adsorption, conversion and cellular targets."""

import argparse
from dataclasses import replace
from pathlib import Path

from physicell import ExtracellularChemistry, Model, PlateSurface, WellFluid
from physicell.extracellular import ExtracellularInventory
from physicell.fluid import liquid_receipts
from physicell.study_profiles import Profile, fingerprint, read_input
from physicell.well_material import inventory_weights
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, events, frames, run_case
    from .protein_study import paired_study
    from .study_controls import perturbation
else:
    from assay_case import HERE, events, frames, run_case
    from protein_study import paired_study
    from study_controls import perturbation

CONFIG = HERE / "profiles/components/reservoir-controls.yaml"


def renewal_with_bath(study, *, config=CONFIG, active=True):
    """Apply the same soluble stocks and surface challenge to a different study."""
    d = read_input(config)
    profile = dict(d["renewal"])
    solute = profile.pop("substrate")
    bath = HERE / d["bath"]
    source = read_input(bath)
    fields = [f for f in source["microenvironment_setup"]["substrates"] if f["name"] != d["free"]]
    inventory = source["well_fluid"]["chemistry"]
    inventory["inventories"][solute] = inventory["inventories"].pop(d["free"])
    for reaction in (*inventory["binding"], *inventory["adsorption"], *inventory["conversions"]):
        for key in ("solute", "partner", "reactant", "complex"):
            if reaction.get(key) == d["free"]:
                reaction[key] = solute
        if d["free"] in reaction.get("products", {}):
            reaction["products"][solute] = reaction["products"].pop(d["free"])
    program = ExtracellularChemistry.read(inventory)
    extras = Profile.read(dict(profile, settings=dict(microenvironment_setup=dict(substrates=fields))))
    if any(f["units"] != "mM" for f in fields):
        raise ValueError("The reference carrier stocks must be supplied in mM")
    fresh = {f["name"]: f["initial_condition"] * 1e6 for f in fields}
    protocol = study.protocol
    exchanges = tuple(replace(e, fresh_nM={**fresh, **e.fresh_nM}) if e.action != "return" else e
                      for e in protocol.exchanges)
    protocol = replace(protocol, exchanges=exchanges, track_medium=True,
                       extracellular_chemistry=program if active else None)
    return replace(study, protocol=protocol, additional_profiles=(*study.additional_profiles, extras),
                   files={**study.files, str(bath.resolve()): fingerprint(bath),
                          str(config.resolve()): fingerprint(config)})


def control(data, *, mobile=True, surface=True, convert=True, irreversible=False, occupied=False, substeps=None,
            dt=None, cells=False, uptake=True, activate=True, incorporate=True, inhibit=True):
    settings = read_input(HERE / data["bath"])
    liquid = WellFluid.read(settings["well_fluid"])
    original = liquid.chemistry
    sites = original.adsorption if surface else ()
    if occupied:
        site, = sites
        sites = (replace(site, initial_occupancy=1),)
        fields = settings["microenvironment_setup"]["substrates"]
        free = next(f for f in fields if f["name"] == site.solute)
        free["initial_condition"] -= site.capacity_fmol / (liquid.initial_ml * 1e9)
    if irreversible:
        sites = tuple(replace(s, dissociation_per_min=0) for s in sites)
    program = None
    if mobile or surface or convert:
        program = replace(original, binding=original.binding if mobile else (), adsorption=sites,
                          conversions=original.conversions if convert else (),
                          substeps=original.substeps if substeps is None else substeps)
    if dt:
        clocks = settings["overall"]
        clocks["max_time"] += (clocks["dt_diffusion"] - dt) / 2
        clocks["dt_diffusion"] = dt
    if cells:
        cell = read_input(HERE / data["cell"])
        for key in ("cell_definitions", "initial_conditions"):
            settings[key] = cell[key]
        p = settings["cell_definitions"][0]["phenotype"]
        chemistry = p["intracellular_chemistry"]
        if not uptake:
            next(r for r in p["metabolism"]["membrane"] if r["substrate"] == data["free"])["kin"] = 0
        if not activate:
            next(r for r in chemistry["reactions"] if r["name"] == "activation")["rate"] = 0
        if not inhibit:
            target = next(r for r in chemistry["reactions"] if r["name"] == "replenish")
            del target["inhibitor"], target["inhibition_half_mM"]
        if not incorporate:
            chemistry["replication"]["analog_weight"] = 0
    model = Model(settings=settings, well_fluid=replace(liquid, chemistry=program), input_root=HERE.parents[1])
    model.validate()
    return model


def trace(folder, data, model):
    liquid = WellFluid.read(model.settings["well_fluid"])
    template = WellFluid.read(read_input(HERE / data["bath"])["well_fluid"]).chemistry
    free, tag = data["free"], data["inventory"]
    external = ExtracellularInventory.resolve(liquid.chemistry or template, free, tag)
    weights, sinks = inventory_weights(model, {free: tag})[free]
    first = next(frames(folder))
    dt = float(model.settings["overall"]["dt_diffusion"])
    amounts = liquid_receipts(folder / "native/medium_events.csv", model, first)
    initial = None
    for f in frames(folder):
        material = f.well_material_fmol()
        pool = material["intracellular"]
        bath = material["field"]
        lost = material["removed"]
        spent = material["reaction_extent"]
        cell = sum(weight * (pool.get(key, 0) + lost.get(key, 0)) for key, weight in weights.items())
        cell_sink = sum(weight * (spent.get(key, 0) + lost.get(key, 0)) for key, weight in sinks.items())
        gain = discard = 0.
        for event in liquid.operations(dt):
            step = round(event.time / dt)
            if step >= round(f.simulation_time / dt):
                continue
            transferred = {key: amounts.withdrawn_fmol[step, key] for key in external.mobile}
            discard += external.dissolved(transferred)
            gain += external.dissolved(event.fresh_mM) * event.add_ml * 1e9 if event.add_ml else 0
        dissolved = external.dissolved(bath)
        plate = external.stationary(material) if liquid.chemistry else 0
        sink = external.lost(material) if liquid.chemistry else 0
        total = dissolved + plate + sink + cell + cell_sink
        if initial is None:
            initial = total
        observed = {name: float(f.cell_column(name).sum(dtype=float)) if f.cell_count else None
                    for name in data["readouts"]}
        yield dict(minute=f.simulation_time, free_fmol=bath[free], complex_fmol=bath[data["complex"]],
                   carrier_fmol=bath[data["carrier"]], product_fmol=bath[data["product"]], mobile_fmol=dissolved,
                   plate_fmol=plate, lost_fmol=sink, cells_fmol=cell, cell_sink_fmol=cell_sink,
                   supplied_fmol=gain, withdrawn_fmol=discard, residual_fmol=total + discard - initial - gain,
                   **observed)


def arms(d):
    yield "free", dict(mobile=False, surface=False, convert=False)
    yield "mobile", dict(surface=False, convert=False)
    yield "plate", dict(mobile=False, convert=False)
    yield "preloaded", dict(mobile=False, convert=False, occupied=True)
    yield "locked", dict(mobile=False, convert=False, irreversible=True)
    yield "conversion", dict(mobile=False, surface=False)
    yield "full", {}
    yield "cells", dict(cells=True)
    yield "cells-free", dict(cells=True, mobile=False, surface=False, convert=False)
    yield "cells-closed", dict(cells=True, uptake=False)
    yield "cells-no-activation", dict(cells=True, activate=False)
    yield "cells-no-inhibition", dict(cells=True, inhibit=False)
    yield "cells-no-incorporation", dict(cells=True, incorporate=False)
    for n in d["substeps"]:
        yield f"substeps-{n}", dict(substeps=n)
    for dt in d["transport_min"]:
        yield f"transport-{dt:g}", dict(dt=dt, cells=True)


def run(output, executable, config=CONFIG, capacity=16):
    d = read_input(config)
    output.mkdir(parents=True)
    comparison = []
    for name, options in arms(d):
        folder = output / name
        model = control(d, **options)
        run_case(folder, executable, model, capacity)
        history = list(trace(folder, d, model))
        write_rows(folder / "inventory.csv", history)
        pre = next(r for r in history if r["minute"] == d["wash_min"])
        exits = [float(row["time"]) for row in events(folder, "cell_fate.csv")
                 if row["event"] == "phase_change" and row["phase_index"] == "2"]
        comparison.append(dict(arm=name, pre_free_fmol=pre["free_fmol"], pre_complex_fmol=pre["complex_fmol"],
                               pre_bound_fmol=pre["plate_fmol"], first_exit_min=min(exits, default=None),
                               peak_error_fmol=max(abs(r["residual_fmol"]) for r in history), **history[-1]))
    write_rows(output / "comparison.csv", comparison)
    return comparison


def paired_controls(output, executable, config, capacity, backend, revision):
    design = read_input(HERE / read_input(config)["surface_controls"])
    base = paired_study(design["compound"])
    for path in design["profiles"]:
        base = base.with_profile(HERE / path)
    base = replace(base, protocol=replace(base.protocol, plate_surface=PlateSurface.read(design["plate_surface"])))
    output.mkdir(parents=True)
    for arm in ("bare", "full", "closed", "no_activation", "no_RNR_binding", "no_incorporation"):
        cells = perturbation(base, "full" if arm == "bare" else arm)
        study = renewal_with_bath(cells, config=config, active=arm != "bare")
        study.run(output / arm, diagnostic=True, executable=executable, backend=backend,
                  revision=revision, capacity=capacity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--backend")
    parser.add_argument("--revision")
    parser.add_argument("--renewal", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("renewal"):
        if not args["backend"] or not args["revision"]:
            parser.error("Supply --backend and --revision for a renewal study")
        paired_controls(**args)
    else:
        args.pop("backend")
        args.pop("revision")
        run(**args)
