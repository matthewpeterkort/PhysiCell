"""Reduced, matched AU565 wells for diagnosing mechanisms before a plate run."""

import argparse
import csv
import math
import random
from dataclasses import replace
from pathlib import Path

from physicell.study_profiles import fingerprint, read_input

if __package__:
    from .au565_phase_comparison import measured_phases
    from .gross_study import PROFILES, gross_study
else:
    from au565_phase_comparison import measured_phases
    from gross_study import PROFILES, gross_study


def diagnostic_tile(source, plating, *, cells, seed, wells, volume_ml=None, control_durations=None,
                    execute_sites=None, bax_traffic=True, profiles_dir=PROFILES, frozen_plate=None, plated_density_factor=1):
    """Scale area and fill together. Optional untreated tracks supply paired phase durations."""
    inputs = read_input(Path(profiles_dir) / "components/gross.yaml")
    if volume_ml is None:
        volume_ml = inputs["protocol"]["volumes_ml"][0]
    study = gross_study(source, profiles_dir=profiles_dir, wells=wells, seeds=(seed,), volumes=(volume_ml,),
                        replication_control=True, bax_traffic=bax_traffic, apoptosis_target_sites=execute_sites)
    protocol = study.protocol
    if not 1 <= cells <= protocol.plated_cells:
        raise ValueError(f"Select between 1 and {protocol.plated_cells} plated cells")
    if (type(plated_density_factor) not in (float, int) or not math.isfinite(plated_density_factor)
            or plated_density_factor <= 0):
        raise ValueError("A plating density multiplier must be positive and finite")
    scale = cells / protocol.plated_cells / plated_density_factor
    area = protocol.area_um2 * scale
    side = math.sqrt(area)
    margin = inputs["tile_edge_margin_um"]
    if not 0 <= margin < side / 2:
        raise ValueError("Tile edge margin must leave positive area for plating")
    mesh = tuple(max(1, round(n * math.sqrt(scale))) for n in protocol.mesh_xy)
    phenotype = study.cell.settings["cell_definitions"][0]["phenotype"]
    chemistry = phenotype["intracellular_chemistry"]
    forks = chemistry["replication"]["forks"]
    loading = forks["origin_licensing"]
    pools = {p["name"]: p for p in chemistry["species"]}
    threshold = loading["minimum_loaded_origins"] * loading["helicases_per_origin"] / 602214076
    free, bound = loading["free_helicase"], loading["loaded_helicase"]
    supply = sum(pools[name].get("initial_fmol", 0) for name in (free, bound))
    if supply < threshold:
        raise ValueError("The sampled phase mixture requires enough helicase to license S-phase cells")
    target = forks["template_bp"] * forks["nucleotides_per_bp"] / 602214076
    late = {row["index"]: row["value"] for row in phenotype["cycle"]["phase_durations"]}
    inputs = dict(study.files)
    pairs = None
    if control_durations:
        path = Path(control_durations).resolve(strict=True)
        pairs = measured_phases(path, 0)
        inputs[str(path)] = fingerprint(path)
        if any(sg2 <= late[2] + late[3] for _, sg2 in pairs):
            raise ValueError("Control S/G2 durations must leave time to copy DNA before the fixed G2 and M")
    if frozen_plate is not None:
        plating = Path(frozen_plate).resolve(strict=True)
        with plating.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != cells:
            raise ValueError("Frozen plate count must match the requested tile")
        if any(not (0 <= float(row["x"]) < side and 0 <= float(row["y"]) < side) for row in rows):
            raise ValueError("Frozen plate lies outside this tile")
        for row in rows:
            phase = int(row.get("phase_index", 0))
            progress = float(row.get("replication_fraction", 0))
            if phase not in range(4) or not 0 <= progress <= 1 or (progress and phase != 1):
                raise ValueError("Incompatible phase and replication progress on frozen plate")
            if progress and (float(row.get("dna_nucleotide_fmol", 0)) + float(row.get("dna_analog_fmol", 0))
                             < progress * target * (1 - 1e-6)):
                raise ValueError("Frozen plate lacks DNA for the supplied progress")
        needs_origins = any(int(row.get("phase_index", 0)) == 1 for row in rows)
    else:
        needs_origins = bool(pairs)
        rng = random.Random(seed)
        plating = Path(plating).resolve()
        with plating.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("x", "y", "z", "type", f"pool_fmol.{free}", f"pool_fmol.{bound}",
                             "phase_index", "phase_elapsed", "replication_fraction", "dna_nucleotide_fmol"))
            for _ in range(cells):
                phase, elapsed, copied = 0, 0, 0
                if pairs:
                    g1, sg2 = rng.choice(pairs)
                    age = rng.random() * (g1 + sg2)
                    loaded = threshold * min(1, age / g1)
                    synthesis = sg2 - late[2] - late[3]
                    for phase, duration in enumerate((g1, synthesis, late[2], late[3])):
                        if age < duration:
                            elapsed = age
                            break
                        age -= duration
                    copied = elapsed / synthesis if phase == 1 else float(phase > 1)
                else:
                    loaded = rng.random() * threshold
                writer.writerow((rng.uniform(margin, side - margin), rng.uniform(margin, side - margin), 0, "epithelial",
                                 supply - loaded, loaded, phase, elapsed, copied if phase == 1 else 0, copied * target))
    if needs_origins or pairs:
        # Native defaults must support the S seeds. Row-specific MCM amounts still take precedence.
        config = read_input(Path(profiles_dir) / "components/replication-control.yaml")
        forks["initial_fired_origins"] = config["seeded_s_origins"]
        pools[bound]["initial_fmol"] = threshold
        pools[free]["initial_fmol"] = supply - threshold
    inputs[str(plating)] = fingerprint(plating)
    method = "sampled control durations and uniform cycle ages" if pairs else "G1 with uniform starting MCM loading"
    if frozen_plate is not None:
        method = "frozen initial rows"
    evidence = replace(protocol.evidence, status="synthetic",
                       method=f"Scaled area and fill at {plated_density_factor:g} times protocol density, {method}",
                       uncertainty="Unmeasured plating state, medium composition and edge effects")
    protocol = replace(protocol, positions=str(plating), plated_cells=cells, volumes_ml=(volume_ml * scale,),
                       area_um2=area, mesh_xy=mesh, evidence=evidence)
    return replace(study, protocol=protocol, files=inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the AU565 concentration table")
    parser.add_argument("output", type=Path, help="New diagnostic directory")
    parser.add_argument("--profiles-dir", type=Path, default=PROFILES)
    parser.add_argument("--add-profile", action="append", type=Path, default=[],
                        help="Apply an additional versioned settings profile after generating the plating state.")
    parser.add_argument("--frozen-plate", type=Path, help="Reuse a fixed plate without sampling new cell states")
    parser.add_argument("--control-durations", type=Path, help="CCDurations.xlsx, CONTROL worksheet only")
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--plated-density-factor", type=float, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--well", action="append", required=True, help="Well ID, including its matched control")
    parser.add_argument("--volume-ml", type=float, help="Fill before scaling, defaults to first protocol volume")
    parser.add_argument("--apoptosis-target-sites", type=int)
    parser.add_argument("--bax-traffic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    study = diagnostic_tile(args.source, args.output / "plate.csv", cells=args.cells, seed=args.seed,
                            wells=args.well, volume_ml=args.volume_ml, control_durations=args.control_durations,
                            execute_sites=args.apoptosis_target_sites, profiles_dir=args.profiles_dir,
                            bax_traffic=args.bax_traffic, frozen_plate=args.frozen_plate,
                            plated_density_factor=args.plated_density_factor)
    for path in args.add_profile:
        study = study.with_profile(path)
    print(study.run(args.output / "study", executable=args.executable, backend=args.backend, revision=args.revision,
                    diagnostic=True, capacity=args.capacity, temporary_snapshots=args.temporary_snapshots))


if __name__ == "__main__":
    main()
