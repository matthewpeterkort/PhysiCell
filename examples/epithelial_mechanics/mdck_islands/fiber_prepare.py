"""Build auditable S1 batches with the same laws in both density groups."""

import argparse
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import tifffile
import yaml
from archive import ARMS, ROOT, digest, read_yaml
from fiber_audit import equilibrium
from fiber_geometry import register
from prepare import coating_fraction, image_radius, make_model, set_surface


def population(model, cells, seed, pop, start, surface):
    if start not in ("isotropic", "cold"):
        raise ValueError("Expected isotropic opening headings or a cold start")
    state_rng, angle_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    settings = model.settings
    rows = settings["initial_conditions"]["cell_positions"]["cells"]
    definitions = settings["cell_definitions"]
    base, = definitions
    p = pop["strong_fraction"]
    weak = pop["weak_relative_strain"]
    if not (0 < p <= 1 and 0 <= weak <= 1):
        raise ValueError("Expected a nonzero strong fraction and a weak relative strain in [0, 1]")
    # The ensemble mean strain is independent of heterogeneity and density.
    strong = (1-(1-p)*weak)/p
    base["phenotype"]["spreading"]["traction"]["contractile_strain"] = pop["mean_strain"]
    base["phenotype"]["motility"].update(speed=pop["preferred_speed_um_min"], persistence_time=pop["persistence_min"])
    base["phenotype"]["cycle"]["phase_transition_rates"][0]["value"] = pop["cycle_entry_per_min"]
    set_surface(model, cells, surface, False)
    plate = settings["plate_surface"]
    traction = base["phenotype"]["spreading"]["traction"]
    stiffness = plate["stiffness_kPa"]
    sites = plate["ligand_sites_per_um2"]
    effective = stiffness/(1+stiffness/traction["cell_modulus_kPa"])
    stress = 1000 * effective * traction["contractile_strain"] * sites/(sites+traction["ligand_half_per_um2"])
    capacities = stress * cells[:, 2] * coating_fraction(cells, plate["coating_disk"])
    height = base["phenotype"]["spreading"]["minimum_height_um"]
    reference = read_yaml("measurement.yaml")["propulsion_reference_area_um2"]
    strong_mask = state_rng.random(len(cells)) < p
    headings = angle_rng.uniform(0, math.tau, len(cells))
    for (x, y, a), bundled, angle, force in zip(cells.tolist(), strong_mask, headings, capacities, strict=True):
        row = dict(position_um=[x, y, 0], volume_um3=a * height)
        if pop["area_scaling"]:
            row["behaviors"] = {"migration speed": float(pop["preferred_speed_um_min"] * a / reference)}
        if start == "isotropic":
            row["motility_angle_rad"] = float(angle)
        row["plate_traction_pN"] = float(force) * (strong if bundled else weak)
        if bundled:
            row["cell_type"] = "bundled"
        rows.append(row)
    other = deepcopy(base)
    other.update(name="bundled", ID=1)
    definitions.append(other)
    for definition, multiplier in zip(definitions, (weak, strong), strict=True):
        definition["phenotype"]["spreading"]["traction"]["contractile_strain"] *= multiplier
    equilibrium(settings)


def build(cells, reach, cfg, seed, spec):
    overrides = {**read_yaml("controls.yaml")["damped_sheet"], **spec.get("mechanics", {})}
    if "area_tension_pN_per_um" in spec:
        raise ValueError("Supply area tension through mechanics.finite_voronoi.area_tension_pN_per_um")
    tension = overrides.pop("finite_voronoi.area_tension_pN_per_um", None)
    overrides["finite_voronoi.radius_um"] = reach
    for rate, value in (spec.get("recovery") or {}).items():
        overrides[f"cell_definitions.0.phenotype.volume.{rate}"] = value
    overrides["overall.max_time"] = spec["time_min"]
    model = make_model(np.empty((0, 3)), cfg, overrides, seed, "baseline.yaml", "sheet.yaml")
    law = model.settings["finite_voronoi"]
    law["basal_fibers"] = spec["basal_fibers"]
    if "anchorage" in spec:
        law["anchorage"] = spec["anchorage"]
    pop = dict(spec["population"])
    scale = spec.get("force_scale", 1)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Force scale must be positive and finite")
    for key in ("drag_pN_min_per_um", "area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um",
                "normal_drag_pN_min_per_um"):
        law[key] *= scale
    if tension is not None:
        law["area_tension_pN_per_um"] = tension * scale
    pop["mean_strain"] *= scale
    population(model, cells, seed, pop, spec["start"], spec["surface"])
    if cycle := spec.get("plate_area_cycle"):
        if pop["cycle_entry_per_min"]:
            raise ValueError("The area response requires zero baseline cycle entry")
        half = cycle["half_area_um2"] * cfg["layer_height_um"]
        rows = [f"{t['name']},volume,increases,cycle entry,{cycle['maximum_per_min']},{half},{cycle['hill']},0"
                for t in model.settings["cell_definitions"]]
        model.settings["cell_rules"] = [dict(enabled=True, csv_data="\n".join(rows)+"\n")]
    model.validate()
    return model


def controls(design, phase):
    if phase == "fixed":
        for name in design["fixed"]["controls"]:
            spec = deepcopy(design)
            spec["time_min"] = spec["fixed"]["time_min"]
            if name == "flat":
                spec["basal_fibers"]["basal_fraction"] = design["fixed"]["flat_recruitment"]
            elif name == "cold":
                spec["start"] = "cold"
            elif name == "uniform":
                spec["population"]["weak_relative_strain"] = design["fixed"]["uniform_relative_strain"]
            elif name != "recruited":
                raise ValueError(f"Unknown control {name}")
            yield name, spec
        return
    for name, changes in design["variants"].items():
        spec = deepcopy(design)
        for block, value in changes.items():
            if block in ("population", "basal_fibers", "mechanics", "anchorage"):
                for key, item in value.items():
                    if block != "mechanics" and key not in design[block]:
                        raise KeyError(key)
                    spec.setdefault(block, {})[key] = item
            elif block in ("surface", "start", "time_min", "force_scale", "reach_factor",
                           "plate_area_cycle", "registration", "recovery"):
                spec[block] = value
            else:
                raise KeyError(block)
        yield name, spec


def opening_geometry(cells, reach, mask, pixel, mode):
    if mode == "phase":
        return cells, reach, {"mode": mode}
    if mode not in ("mask", "mask_and_volume", "analytic", "analytic_and_volume"):
        raise ValueError("Unknown opening registration")
    center, target, scale = register(cells, reach, mask, pixel, raster=mode.startswith("mask"))
    adjusted = cells.copy()
    adjusted[:, :2] = (cells[:, :2]-center)*scale+target
    if mode.endswith("_and_volume"):
        adjusted[:, 2] *= mask.sum()*pixel**2/cells[:, 2].sum()
    return adjusted, reach*scale, dict(mode=mode, original_um=center.tolist(),
                                      registered_um=target.tolist(), scale=float(scale))


def prepare(cache, batch, phase, plan, islands, seeds, thresholds):
    cfg = read_yaml("comparison.yaml")
    design = read_yaml("fibers.yaml")
    if phase != "fixed":
        if not plan:
            raise ValueError("Supply the parameter design")
        patch = read_yaml(plan)
        for block in ("population", "basal_fibers"):
            if block in patch:
                design[block].update(patch.pop(block))
        design.update(patch)
    if phase != "evaluate" and not set(islands) <= set(read_yaml("fibers.yaml")["development"]):
        raise ValueError("Reserved islands cannot enter parameter selection")
    if phase == "evaluate" and (not design.get("locked") or len(design["variants"]) != 1):
        raise ValueError("Evaluation requires one locked design")
    target = cache / "inputs" / batch
    target.mkdir(parents=True, exist_ok=False)
    sources = ["comparison.yaml", "measurement.yaml", "controls.yaml", "phase.yaml", "boundary.yaml", "fiber_geometry.py",
               "prepare.py", "fiber_prepare.py", "fiber_audit.py", "fibers.yaml", "sheet.yaml", "baseline.yaml", "batch.sbatch"]
    if plan:
        sources.append(plan)
    cases = {}
    manifest = dict(phase=phase, sources={s: digest(ROOT/s) for s in sources}, cases=cases)
    shutil.copyfile(ROOT / "batch.sbatch", target / "batch.sbatch")
    for arm in ARMS:
        for island in islands:
            mask_file = cache/"data"/arm/island/"domain.tif"
            opening = tifffile.imread(mask_file, key=0) > 0
            for threshold in thresholds:
                path = cache / "segments_phase" / arm / island / f"cells_{threshold}.csv"
                cells = np.loadtxt(path, delimiter=",", skiprows=1)
                reach = image_radius(cells, path.parent, cfg)
                geometries = {}
                for seed in seeds:
                    for control, spec in controls(design, phase):
                        target_reach = reach * spec.get("reach_factor", 1)
                        mode = spec.get("registration", "phase")
                        key = (target_reach, mode)
                        if key not in geometries:
                            geometries[key] = opening_geometry(cells, target_reach, opening, cfg["pixel_um"], mode)
                        initial, support, transform = geometries[key]
                        model = build(initial, support, cfg, seed, spec)
                        name = f"{arm}-{island}-{control}-{seed}-{threshold}"
                        output = target / f"{name}.yaml"
                        output.write_text(yaml.dump(model.settings, Dumper=yaml.CSafeDumper, sort_keys=False))
                        if name in cases:
                            raise ValueError(f"Repeated case {name}")
                        cases[name] = dict(arm=arm, island=island, seed=seed, control=control,
                                           prominence=threshold, count=len(cells), cell_hash=digest(path),
                                           sha256=digest(output), time_min=spec["time_min"], registration=transform,
                                           surface=spec["surface"])
    (target/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"{len(cases)} cases in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("batch")
    parser.add_argument("--phase", choices=("fixed", "fit", "evaluate"), default="fixed")
    parser.add_argument("--plan")
    parser.add_argument("--islands", nargs="+")
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    design, cfg = read_yaml("fibers.yaml"), read_yaml("comparison.yaml")
    subset = args.islands or design["development"][:1]
    seg = cfg["segmentation"]
    prepare(args.cache, args.batch, args.phase, args.plan, subset,
            cfg["seeds"] if args.all_seeds else cfg["seeds"][:1],
            seg["sensitivity_log"] if args.sensitivity else [seg["prominence_log"]])
