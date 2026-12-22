"""Cross depth, seeding density and top supply with the same plate and molecular program."""

import argparse
import csv
import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
from physicell import LiquidEvent, PlateSurface, Snapshot, SurfaceGas, WellGeometry
from physicell.study_profiles import fingerprint, read_input
from physicell.well_observations import write_rows

if __package__:
    from .field_capacity import renewal_with_tracer
    from .protein_study import paired_study
else:
    from field_capacity import renewal_with_tracer
    from protein_study import paired_study

HERE = Path(__file__).parent


def studies(config):
    design = read_input(config)
    base = paired_study(design["compound"])
    for profile in design["profiles"]:
        base = base.with_profile(HERE / profile)
    if design.get("tracer_profile"):
        base = renewal_with_tracer(profile=HERE / design["tracer_profile"], study=base)
    p, plan = base.protocol, base.observation
    period = design["end_min"]
    observation = replace(plan, interval_min=design["interval_min"], holdouts=(),
                          cell_readouts=tuple(dict.fromkeys((*plan.cell_readouts, *design["readouts"]))),
                          local_field_substrates=("oxygen",))
    for positions, n, boundary in itertools.product(design["positions"], design["layers"], design["surface_gases"]):
        gas = SurfaceGas.read(boundary)
        with (HERE / positions).open() as stream:
            cells = len(list(csv.DictReader(stream)))
        protocol = replace(p, end_min=period, exchanges=tuple(e for e in p.exchanges if e.time_min < period),
                           positions=positions, plated_cells=cells, track_medium=True,
                           mesh_xy=tuple(design.get("mesh_xy", p.mesh_xy)),
                           geometry=WellGeometry.read(design["geometry"]) if design.get("geometry") else p.geometry,
                           liquid_events=tuple(LiquidEvent.read(op) for op in design.get("liquid_events", ())),
                           plate_surface=PlateSurface.read(design["plate_surface"]),
                           wells=tuple(w for w in p.wells if w.name == w.control),
                           volumes_ml=tuple(design["volumes_ml"]), liquid_layers=n,
                           mixing="depth_resolved" if n > 1 else "vertically_mixed", surface_gases=(gas,))
        name = f"cells-{cells}-layers-{n}-velocity-{gas.velocity_um_per_min:g}"
        yield name, replace(base, protocol=protocol, observation=observation,
                            files={**base.files, str(config.resolve()): fingerprint(config)})


def oxygen_budget(case, directory):
    # Only valid when recording every diffusion step. Compare actual uptake with
    # field amounts and gas transfers. A phase transition can invalidate the
    # last stored rate, so also retain the observed population at each step.
    dt = float(case.model.settings["overall"]["dt_diffusion"])
    if float(case.model.settings["save"]["full_data"]["interval"]) != dt:
        raise ValueError("Oxygen budget requires one image per transport step")
    initial = Snapshot(directory / "native" / "initial.json")
    opening = initial.well_material_fmol()["field"]["oxygen"]
    with (directory / "exchanges.csv").open() as stream:
        transfers = {round(float(r["time_min"]) / dt): float(r["incoming_fmol"]) - float(r["discarded_fmol"])
                     for r in csv.DictReader(stream) if r["substrate"] == "oxygen"}
    uptake = supplied = 0.
    for number, path in enumerate(sorted((directory / "native").glob("output*.json")), start=1):
        frame = Snapshot(path)
        supplied += transfers.get(number - 1, 0)
        gas = frame.metadata["well_fluid"]["gas_net_fmol"]["oxygen"]
        oxygen = frame.substrate("oxygen").reshape(len(frame.mesh.coordinates[2]), -1)
        uptake += dt * frame.cell_column("metabolic_uptake_oxygen").sum(dtype=float)
        amount = frame.well_material_fmol()["field"]["oxygen"]
        weights = frame.liquid_columns()
        if weights is None:
            bottom, top, mean = oxygen[0].mean(dtype=float), oxygen[-1].mean(dtype=float), oxygen.mean(dtype=float)
        else:
            layers = oxygen @ weights
            bottom, top, mean = layers[0], layers[-1], layers.mean()
        yield dict(minute=frame.simulation_time, cells=frame.cell_count,
                   depth_um=frame.metadata["well_fluid"]["depth_um"],
                   bottom_mM=bottom, top_mM=top, mean_mM=mean, gas_fmol=gas, net_added_fmol=supplied,
                   uptake_fmol=uptake, field_fmol=amount, residual_fmol=amount + uptake - gas - supplied - opening,
                   oxidative_fmol_min=frame.cell_column("atp_oxidative").sum(dtype=float),
                   total_atp_fmol_min=frame.cell_column("atp_total").sum(dtype=float))


def run(output, config, **options):
    output.mkdir(parents=True)
    rows = []
    for name, study in studies(config):
        study.run(output / name, diagnostic=True, **options)
        for case in study.resolve():
            path = output / name / case.key
            trace = list(oxygen_budget(case, path))
            write_rows(path / "oxygen.csv", trace)
            rows.append(dict(arm=name, path=case.key, **trace[-1],
                             peak_residual_fmol=max(abs(r["residual_fmol"]) for r in trace)))
    write_rows(output / "comparison.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "profiles/components/oxygen-controls.yaml")
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--capacity", type=int, default=64)
    run(**vars(parser.parse_args()))
