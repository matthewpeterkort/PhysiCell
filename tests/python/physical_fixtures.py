"""Small physical test cases assembled from the editable flat well inputs."""

from dataclasses import replace
from pathlib import Path

from physicell import Model, WellFluid
from physicell.extracellular import ExtracellularInventory
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from physicell.well_material import inventory_weights

ROOT = Path(__file__).resolve().parents[2]
RESERVOIR_CONFIG = ROOT / "examples/flat_well/profiles/components/reservoir-controls.yaml"
RESERVOIR = ROOT / "examples/flat_well/reservoir.yaml"


def reservoir_control(*, mobile=True, surface=True, convert=True, irreversible=False, occupied=False,
                      substeps=None, dt=None, cells=False, uptake=True, activate=True,
                      incorporate=True, inhibit=True):
    config = read_input(RESERVOIR_CONFIG)
    settings = read_input(ROOT / "examples/flat_well" / config["bath"])
    liquid = WellFluid.read(settings["well_fluid"])
    original = liquid.chemistry
    sites = original.adsorption if surface else ()
    if occupied:
        site, = sites
        sites = (replace(site, initial_occupancy=1),)
        free = next(f for f in settings["microenvironment_setup"]["substrates"] if f["name"] == site.solute)
        free["initial_condition"] -= site.capacity_fmol / (liquid.initial_ml * 1e9)
    if irreversible:
        sites = tuple(replace(s, dissociation_per_min=0) for s in sites)
    bath_chemistry = None
    if mobile or surface or convert:
        bath_chemistry = replace(original, binding=original.binding if mobile else (), adsorption=sites,
                                 conversions=original.conversions if convert else (),
                                 substeps=original.substeps if substeps is None else substeps)
    if dt:
        settings["overall"]["max_time"] += (settings["overall"]["dt_diffusion"] - dt) / 2
        settings["overall"]["dt_diffusion"] = dt
    if cells:
        cell = read_input(ROOT / "examples/flat_well" / config["cell"])
        for key in ("cell_definitions", "initial_conditions"):
            settings[key] = cell[key]
        phenotype = settings["cell_definitions"][0]["phenotype"]
        chemistry = phenotype["intracellular_chemistry"]
        if not uptake:
            next(r for r in phenotype["metabolism"]["membrane"] if r["substrate"] == config["free"])["kin"] = 0
        if not activate:
            next(r for r in chemistry["reactions"] if r["name"] == "activation")["rate"] = 0
        if not inhibit:
            target = next(r for r in chemistry["reactions"] if r["name"] == "replenish")
            del target["inhibitor"], target["inhibition_half_mM"]
        if not incorporate:
            chemistry["replication"]["analog_weight"] = 0
    model = Model(settings=settings, well_fluid=replace(liquid, chemistry=bath_chemistry), input_root=ROOT)
    model.validate()
    return model


def reservoir_history(folder, model, frames):
    config = read_input(RESERVOIR_CONFIG)
    liquid = WellFluid.read(model.settings["well_fluid"])
    template = WellFluid.read(read_input(ROOT / "examples/flat_well" / config["bath"])["well_fluid"]).chemistry
    external = ExtracellularInventory.resolve(liquid.chemistry or template, config["free"], config["inventory"])
    weights, sinks = inventory_weights(model, {config["free"]: config["inventory"]})[config["free"]]
    first = next(frames(folder))
    dt = float(model.settings["overall"]["dt_diffusion"])
    receipts = liquid_receipts(folder / "native/medium_events.csv", model, first)
    initial = None
    for frame in frames(folder):
        material = frame.well_material_fmol()
        pool, bath = material["intracellular"], material["field"]
        lost, spent = material["removed"], material["reaction_extent"]
        cell = sum(w * (pool.get(k, 0) + lost.get(k, 0)) for k, w in weights.items())
        cell_sink = sum(w * (spent.get(k, 0) + lost.get(k, 0)) for k, w in sinks.items())
        gain = discard = 0.0
        for event in liquid.operations(dt):
            step = round(event.time / dt)
            if step < round(frame.simulation_time / dt):
                withdrawn = {k: receipts.withdrawn_fmol[step, k] for k in external.mobile}
                discard += external.dissolved(withdrawn)
                if event.add_ml:
                    gain += external.dissolved(event.fresh_mM) * event.add_ml * 1e9
        dissolved = external.dissolved(bath)
        plate = external.stationary(material) if liquid.chemistry else 0
        sink = external.lost(material) if liquid.chemistry else 0
        total = dissolved + plate + sink + cell + cell_sink
        if initial is None:
            initial = total
        observed = {name: float(frame.cell_column(name).sum(dtype=float)) if frame.cell_count else None
                    for name in config["readouts"]}
        yield dict(minute=frame.simulation_time, free_fmol=bath[config["free"]],
                   complex_fmol=bath[config["complex"]], carrier_fmol=bath[config["carrier"]],
                   product_fmol=bath[config["product"]], mobile_fmol=dissolved, plate_fmol=plate,
                   lost_fmol=sink, cells_fmol=cell, cell_sink_fmol=cell_sink, supplied_fmol=gain,
                   withdrawn_fmol=discard, residual_fmol=total + discard - initial - gain, **observed)


def geometry_model(config, shape, n, dt, offset):
    import math

    import numpy as np
    from physicell import WellGeometry

    d = read_input(config)
    settings = read_input(ROOT / "examples/flat_well" / d["model"])
    radius = d["diameter_um"] / 2
    side = d["diameter_um"] if shape == "disk" else math.sqrt(math.pi) * radius
    width = side / n
    settings["domain"].update(x_min=-side / 2, x_max=side / 2, y_min=-side / 2, y_max=side / 2,
                              dx=width, dy=width)
    settings["overall"].update(max_time=d["end_min"] - dt / 2, dt_diffusion=dt)
    settings["save"]["full_data"]["interval"] = d["sample_min"]
    program = settings["well_fluid"]
    program["initial_ml"] = math.pi * radius**2 * settings["domain"]["dz"] / 1e12
    if shape == "disk":
        program["geometry"] = WellGeometry(shape=shape, center_um=(0, 0), radius_um=radius)._settings()
    event, = program["events"]
    grid = (np.arange(n) + 0.5) * width - side / 2
    mask = ((grid[None, :] - offset)**2 + grid[:, None]**2 <= d["pulse_radius_um"]**2)
    weights = mask.astype(int).ravel().tolist()
    event.update(duration_min=0, withdrawal_mask=weights, addition_mask=weights)
    model = Model(settings=settings)
    model.validate()
    return model
