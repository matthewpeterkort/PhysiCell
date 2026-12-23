"""Create a reproducible numerical pretreatment plate independently of study outcomes."""

import csv
import math
import random
from dataclasses import asdict

from physicell import FounderPlan, materialize_founder_csv
from physicell.study_profiles import canonical, read_input

MOLECULES_PER_FMOL = 6.02214076e8


def _positions(stream, count, side, margin, meshes, disk):
    if margin < 0 or 2 * margin >= side or not math.isfinite(margin):
        raise ValueError("Plate edge margin must leave space for cells")
    if not meshes or any(type(n) is not int or n < 1 for mesh in meshes for n in mesh):
        raise ValueError("Supply a nonempty list of positive lateral grids")
    radius = side / 2
    if disk and any(not any(
        ((i + 0.5) / nx - 0.5)**2 + ((j + 0.5) / ny - 0.5)**2 <= 0.25
        for i in range(nx) for j in range(ny)) for nx, ny in meshes):
        raise ValueError("No wet voxel centers in a plating mesh")
    # Reuse exact positions under refinement. A disk also requires a wet
    # voxel center in each requested mesh at that position.
    for _ in range(count):
        while True:
            x, y = (stream.uniform(margin, side - margin) for _ in range(2))
            if not disk:
                break
            if math.hypot(x - radius, y - radius) > radius - margin:
                continue
            if all(math.hypot((int(x / side * nx) + 0.5) / nx - 0.5,
                              (int(y / side * ny) + 0.5) / ny - 0.5) <= 0.5 for nx, ny in meshes):
                break
        yield x, y


def plate(directory, *, phenotype, cell, count, side, meshes, disk, seed, g1_min, s_min, reserve_min,
          edge_margin_um, fields):
    """Age is drawn from the stable age density of a fixed-duration doubling population.

    Durations set only the starting mix. All cell decisions after time zero
    belong to the configured cycle, chemistry and environment.
    """
    clocks = {r["index"]: r["value"] for r in phenotype["cycle"]["phase_durations"]}
    durations = (g1_min, s_min, clocks[2], clocks[3])
    if not all(math.isfinite(t) and t > 0 for t in durations) or not math.isfinite(reserve_min) or reserve_min < 0:
        raise ValueError("Require positive phase windows and a nonnegative opening reserve")
    chemistry = phenotype["intracellular_chemistry"]
    pools = {p["name"]: p.get("initial_fmol", 0) for p in chemistry["species"]}
    replication = chemistry["replication"]
    forks = replication["forks"]
    licensing = forks["origin_licensing"]
    free, bound = licensing["free_helicase"], licensing["loaded_helicase"]
    supply = pools[free] + pools[bound]
    load = pools[bound]
    bases = {replication["nucleotide"]: forks["nucleotides_per_bp"], **forks.get("additional_nucleotides_per_bp", {})}
    genome = forks["template_bp"]
    reserve_bp = 2 * forks["initial_fired_origins"] * forks["speed_bp_per_min"] * reserve_min
    random_xy = random.Random(f"{seed}/plate")
    ages = random.Random(f"{seed}/age")
    path = directory / "ages.csv"
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "z", "type", f"pool_fmol.{free}", f"pool_fmol.{bound}", "phase_index",
                         "phase_elapsed", "replication_fraction", "dna_nucleotide_fmol",
                         *("pool_fmol." + base for base in bases)))
        for x, y in _positions(random_xy, count, side, edge_margin_um, meshes, disk):
            age = -sum(durations) * math.log2(1 - ages.random() / 2)
            loaded = load * min(1, age / g1_min)
            for phase, duration in enumerate(durations):
                if age < duration:
                    break
                age -= duration
            copied = (age / s_min if phase == 1 else int(phase > 1)) * genome
            reserve = min(reserve_bp, genome - copied) if phase == 1 else 0
            writer.writerow((x, y, 0, cell, supply - loaded, loaded, phase, age, copied / genome if phase == 1 else 0,
                             copied * forks["nucleotides_per_bp"] / MOLECULES_PER_FMOL,
                             *(pools[base] + reserve * ratio / MOLECULES_PER_FMOL for base, ratio in bases.items())))
    if not fields:
        return path
    plan = FounderPlan.read(dict(source="synthetic", mode="lognormal", cell_type=cell,
                                 seed=seed, output="plate.csv", fields=fields))
    receipt = materialize_founder_csv(plan, path, "plate.csv", root=directory)
    (directory / "founder.json").write_text(canonical(asdict(receipt)))
    return directory / "plate.csv"


def enable_initial_s(phenotype, origin_file):
    """Supply enough default licenses to validate imported S phases before row overrides."""
    chemistry = phenotype["intracellular_chemistry"]
    forks = chemistry["replication"]["forks"]
    config = read_input(origin_file)
    forks["initial_fired_origins"] = config["seeded_s_origins"]
    licensing = forks["origin_licensing"]
    free, bound = licensing["free_helicase"], licensing["loaded_helicase"]
    pools = {p["name"]: p for p in chemistry["species"]}
    total = sum(pools[name].get("initial_fmol", 0) for name in (free, bound))
    load = licensing["minimum_loaded_origins"] * licensing["helicases_per_origin"] / MOLECULES_PER_FMOL
    if load > total:
        raise ValueError("The initial helicase supply cannot support S phase")
    pools[bound]["initial_fmol"] = load
    pools[free]["initial_fmol"] = total - load
