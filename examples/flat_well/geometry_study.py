"""Match disk and square capacity, then refine mixing at fixed detector locations."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from physicell import Model, WellGeometry
from physicell.fluid import liquid_receipts
from physicell.study_profiles import read_input
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, frames, run_case
else:
    from assay_case import HERE, frames, run_case

CONFIG = HERE / "profiles/components/geometry-controls.yaml"


def configuration(d, shape, n, dt, offset):
    settings = read_input(HERE / d["model"])
    diameter = d["diameter_um"]
    radius = diameter / 2
    side = diameter if shape == "disk" else math.sqrt(math.pi) * radius
    width = side / n
    domain = settings["domain"]
    domain.update(x_min=-side/2, x_max=side/2, y_min=-side/2, y_max=side/2, dx=width, dy=width)
    settings["overall"].update(max_time=d["end_min"] - dt/2, dt_diffusion=dt)
    settings["save"]["full_data"]["interval"] = d["sample_min"]
    program = settings["well_fluid"]
    program["initial_ml"] = math.pi * radius**2 * domain["dz"] / 1e12
    if shape == "disk":
        geometry = WellGeometry(shape=shape, center_um=(0, 0), radius_um=radius)
        program["geometry"] = geometry._settings()
    event, = program["events"]
    # The pulse is instantaneous at every dt. Hold the injected mass fixed.
    grid = (np.arange(n) + 0.5) * width - side / 2
    mask = (grid[None, :] - offset)**2 + grid[:, None]**2 <= d["pulse_radius_um"]**2
    weights = mask.astype(int).ravel().tolist()
    event.update(duration_min=0, withdrawal_mask=weights, addition_mask=weights)
    model = Model(settings=settings)
    model.validate()
    return model


def signals(frame, d):
    x, y, _ = frame.mesh.coordinates
    centers = np.array(x)[None, :]
    rows = np.array(y)[:, None]
    volumes = frame.voxel_volumes_um3().reshape(len(y), len(x))
    tracer = frame.substrate(d["tracer"]).reshape(volumes.shape)
    for dx in d["detectors_um"]:
        mask = ((centers - dx)**2 + rows**2 <= d["detector_radius_um"]**2) & (volumes > 0)
        if not mask.any():
            raise ValueError("A detector has no wet samples at this resolution")
        yield float(np.average(tracer[mask], weights=volumes[mask]))


def run(output, executable, config=CONFIG):
    d = read_input(config)
    output.mkdir(parents=True)
    rows = []
    for shape, n, dt, offset in itertools.product(("disk", "square"), d["sizes"], d["steps_min"],
                                                 d["pulse_offsets_um"]):
        folder = output / f"{shape}-{n}-{dt:g}-{offset:g}"
        model = configuration(d, shape, n, dt, offset)
        run_case(folder, executable, model, 8)
        first = next(frames(folder))
        log = liquid_receipts(folder / "native/medium_events.csv", model, first)
        field = d["tracer"]
        added = log[0, field][2] - log[0, field][1]
        trace = []
        arrival = {}
        for frame in frames(folder):
            amount = frame.well_material_fmol()["field"][field]
            values = dict(zip(d["detectors_um"], signals(frame, d), strict=True))
            for k, value in values.items():
                if value >= d["arrival_mM"]:
                    arrival.setdefault(k, frame.simulation_time)
            trace.append(dict(time_min=frame.simulation_time, tracer_fmol=amount,
                              **{f"detector_{k}_mM": v for k, v in values.items()}))
        write_rows(folder / "detectors.csv", trace)
        rows.append(dict(shape=shape, width=n, dt_min=dt, offset_um=offset, added_fmol=added,
                         peak_drift_fmol=max(abs(r["tracer_fmol"] - added) for r in trace[1:]),
                         **{f"arrival_{k}_min": arrival.get(k) for k in values}, **trace[-1]))
    write_rows(output / "comparison.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    run(**vars(parser.parse_args()))
