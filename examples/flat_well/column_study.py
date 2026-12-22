"""Compare native uptake with a closed diffusion column and a Robin sink at the plate."""

from __future__ import annotations

import argparse
import itertools
import math
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
from physicell import Model, Snapshot, WellFluid
from physicell.study_profiles import read_input
from physicell.well_observations import write_rows

HERE = Path(__file__).parent


def solution(sink, time, depth, diffusivity, layers):
    """Continuum solution for unit initial concentration. Mean, surface and layer averages."""
    if not sink:
        return 1., 1., np.ones(layers)
    fourier = diffusivity * time / depth**2
    biot = sink * depth / diffusivity
    edges = np.linspace(0, 1, layers + 1)
    surface, mean = 0., 0.
    profile = np.zeros(layers)
    # Bound neglected modes far below double precision at the requested time.
    for index in range(1 + math.ceil(math.sqrt(50 / fourier) / math.pi)):
        lo, hi = index * math.pi, (index + 0.5) * math.pi
        for _ in range(64):
            root = (lo + hi) / 2
            if root * math.tan(root) < biot:
                lo = root
            else:
                hi = root
        term = 4 * math.sin(root) / (2 * root + math.sin(2 * root)) * math.exp(-root**2 * fourier)
        surface += term * math.cos(root)
        mean += term * math.sin(root) / root
        profile -= np.diff(np.sin(root * (1 - edges))) * layers * term / root
    return mean, surface, profile


def run(output, executable, config):
    settings = read_input(config)
    output.mkdir(parents=True)
    results = []
    for i, (speed, mesh) in enumerate(itertools.product(settings["transfer_um_per_min"], settings["refinement"])):
        path = output / f"case-{i:03}"
        source = HERE / settings["model"]
        model = Model.from_yaml(source, input_root=HERE.parents[1])
        sensor = model.get_cell_type("sensor")
        metabolism = sensor.phenotype.metabolism
        sensor.configure(metabolism=replace(metabolism, membrane=(replace(metabolism.membrane[0], kin=speed),)))
        dt, n = mesh["dt_min"], mesh["layers"]
        time = settings["duration_min"]
        model.settings["overall"].update(dt_diffusion=dt, max_time=time - dt / 2)
        fluid = replace(WellFluid.read(model.settings["well_fluid"]), layers=n)
        model.settings["well_fluid"] = fluid._settings()
        model.validate()
        inputs = path.with_suffix(".yaml")
        inputs.write_text(model.to_yaml())
        result = subprocess.run([executable.resolve(), inputs, "--run-dir", path, "--snapshots", "on",
                                 "--snapshot-format", "compact", "--capacity", "8"],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        path.with_suffix(".log").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(result.stdout[-1500:])
        initial, final = (Snapshot(path / f"{key}.json") for key in ("initial", "final"))
        if final.cell_count != 1 or not math.isclose(final.simulation_time, time):
            raise ValueError("Column test requires one living consumer throughout")
        substrate, = initial.substrates
        profile = final.substrate(substrate.name).astype(float)
        height = initial.metadata["well_fluid"]["depth_um"]
        area = initial.metadata["well_fluid"]["area_um2"]
        sink = float(initial.cell_column("total_volume")[0]) ** (2 / 3) * speed / area
        field, = model.settings["microenvironment_setup"]["substrates"]
        d = float(field["physical_parameter_set"]["diffusion_coefficient"])
        mean, surface, reference = solution(sink, time, height, d, n)
        amounts = final.well_material_fmol()
        uptake = amounts["intracellular"]["membrane_" + substrate.name]
        residual = amounts["field"][substrate.name] + uptake - initial.well_material_fmol()["field"][substrate.name]
        results.append(dict(case=path.name, sink_um_min=sink, layers=n, dt_min=dt, bottom_mM=profile[0],
                            mean_mM=profile.mean(), surface_mM=surface, analytic_bottom_layer_mM=reference[0],
                            analytic_mean_mM=mean, max_layer_error_mM=np.max(np.abs(profile - reference)),
                            cell_fmol=uptake, residual_fmol=residual,
                            wall_s=float(re.search(r"Simulation wall time: ([.e0-9+-]+)", result.stdout)[1])))
    write_rows(output / "comparison.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "profiles/components/column-controls.yaml")
    run(**vars(parser.parse_args()))
