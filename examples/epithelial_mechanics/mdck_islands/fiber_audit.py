"""Check the physical inputs before reserving a device for a calibration batch."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from archive import digest
from prepare import coating_fraction


def equilibrium(settings):
    rows = settings["initial_conditions"]["cell_positions"]["cells"]
    definitions = {cell["name"]: cell["phenotype"] for cell in settings["cell_definitions"]}
    default = settings["initial_conditions"]["cell_positions"]["defaults"]["cell_type"]
    types = [r.get("cell_type", default) for r in rows]
    target = {}
    heights = {}
    surface = settings["plate_surface"]
    for name, cell in definitions.items():
        p = cell["spreading"]
        if p["maximum_height_um"] != p["minimum_height_um"]:
            raise ValueError("The S1 equilibrium assumes fixed height")
        heights[name] = p["maximum_height_um"]
        f = p["traction"]
        compliance = 1/surface["stiffness_kPa"] + 1/f["cell_modulus_kPa"]
        occupied = 1/(1+f["ligand_half_per_um2"]/surface["ligand_sites_per_um2"])
        target[name] = 1000*f["contractile_strain"]*occupied/compliance
    circles = np.array([[*row["position_um"][:2], row["volume_um3"]/heights[t]]
                        for t, row in zip(types, rows, strict=True)])
    load = [row["plate_traction_pN"] for row in rows]
    expected = circles[:, 2] * coating_fraction(circles, surface["coating_disk"]) * [target[t] for t in types]
    if not np.allclose(expected, load, rtol=1e-8, atol=1e-5):
        raise ValueError("Opening force is inconsistent with ongoing contractile strain and coating")


def verify(folder):
    cases = json.loads((folder/"manifest.json").read_text())["cases"]
    paths = {f.stem for f in folder.glob("*.yaml")}
    if set(cases) != paths or not cases:
        raise ValueError("Missing or unexpected simulation inputs")
    shared = {}
    for name, case in cases.items():
        model = folder/f"{name}.yaml"
        if digest(model) != case["sha256"]:
            raise ValueError(f"Changed input {model}")
        settings = yaml.load(model.read_text(), Loader=yaml.CSafeLoader)
        equilibrium(settings)
        del settings["initial_conditions"], settings["finite_voronoi"]["radius_um"]
        disk = settings["plate_surface"]["coating_disk"]
        del disk["center_x_um"], disk["center_y_um"]
        if case.get("surface") == "image":
            disk.pop("radius_um")
        del settings["options"]["random_seed"]
        if shared.setdefault(case["control"], settings) != settings:
            raise ValueError("Kinetic laws differ across islands or seeds")
    print(f"{len(cases)} equilibrium inputs, {len(shared)} shared laws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
