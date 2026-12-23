"""Freeze the reference schedule or a reduced well into portable study inputs."""

import argparse
import math
from dataclasses import asdict, replace
from pathlib import Path

import yaml
from physicell import ExtracellularChemistry, PlateSurface, PlateWash, SurfaceGas, WellGeometry
from physicell.assay import FieldOfView
from physicell.study import SummaryPlan, WellStudy
from physicell.study_profiles import Evidence, Profile, canonical, fingerprint, read_input, resolve_profiles

if __package__:
    from .culture_plate import enable_initial_s, plate
    from .gross_study import PROFILES, gross_study
else:
    from culture_plate import enable_initial_s, plate
    from gross_study import PROFILES, gross_study

CONFIG = PROFILES / "components/culture.yaml"


def _strip_optional(data):
    if isinstance(data, dict):
        return {k: _strip_optional(v) for k, v in data.items() if v is not None}
    if isinstance(data, (tuple, list)):
        return [_strip_optional(v) for v in data]
    return data


def freeze(study, directory):
    """Keep a complete model recipe, the exact starting plate and its hash together."""
    settings = asdict(study)
    settings.pop("input_root")
    sources = settings.pop("files")
    positions = Path(study.protocol.positions)
    settings["protocol"]["positions"] = positions.relative_to(directory).as_posix()
    settings["input_sha256"] = {positions.name: fingerprint(positions)}
    path = directory / "study.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, **_strip_optional(settings)}, sort_keys=False))
    (directory / "sources.json").write_text(canonical({"sha256": sources, "study_sha256": fingerprint(path)}))
    return WellStudy.from_yaml(path)


def _grid(area, kind):
    if kind == "square":
        return math.sqrt(area), None
    if kind != "disk":
        raise ValueError("Select the disk or equal-area square")
    radius = math.sqrt(area / math.pi)
    return 2 * radius, WellGeometry(shape=kind, radius_um=radius, center_um=(radius, radius))


def _window(entry, side):
    bounds = {k: tuple(x * side for x in entry[k]) for k in ("x", "y")}
    return FieldOfView.read({**entry, **bounds})


def _condition(recipe, name, override):
    if name not in recipe["conditions"]:
        raise ValueError(f"Unknown culture condition {name!r}")
    changes = {**recipe["conditions"][name], **(override or {})}
    optional = {"add", "omit", "drop_fields", "mesh_multiplier", "stop_at_refresh"}
    allowed = {"stocks_nM", "clocks_min", "surface_gases", "geometry", "layers", "extracellular",
               "wash", "surface", "spindle", "volumes_ml"}
    if extra := changes.keys() - allowed - optional:
        raise ValueError(f"Unknown culture overrides {sorted(extra)}")
    for key in ("stocks_nM", "clocks_min"):
        if key in changes:
            changes[key] = {**recipe[key], **changes[key]}
    return {**recipe, **changes}


def _protocol(base, recipe, data, geometry, positions, area, mesh, evidence):
    stocks = dict(recipe["stocks_nM"])
    for field in recipe.get("drop_fields", ()):
        stocks.pop(field)
    scale = data["cells"] / base.plated_cells
    exchanges = tuple(replace(e, fresh_nM={**e.fresh_nM, **stocks}) for e in base.exchanges)
    if recipe.get("stop_at_refresh"):
        if len(exchanges) != 2:
            raise ValueError("Select one treatment and one refresh to end exposure at refresh")
        first, second = exchanges
        exchanges = first, replace(second, fresh_nM={k: 0 if v == "dose" else v for k, v in second.fresh_nM.items()})
    layers = recipe["layers"]
    wash, surface, bath = recipe["wash"], recipe["surface"], recipe["extracellular"]
    return replace(base, plated_cells=data["cells"], positions=str(positions), evidence=evidence,
                   area_um2=area, volumes_ml=tuple(v * scale for v in base.volumes_ml), mesh_xy=mesh,
                   geometry=geometry, track_medium=True, liquid_layers=layers,
                   mixing="depth_resolved" if layers > 1 else "vertically_mixed",
                   plate_washes=tuple(PlateWash(time=e.time_min, **wash) for e in exchanges) if wash else (),
                   plate_surface=PlateSurface.read(surface) if surface else None,
                   surface_gases=tuple(SurfaceGas.read(g) for g in recipe["surface_gases"]),
                   initial_nM={**base.initial_nM, **stocks}, exchanges=exchanges,
                   extracellular_chemistry=ExtracellularChemistry.read(bath) if bath else None)


def build(source, directory, *, size, replicate, wells, drug, program, config=CONFIG, condition="medium", override=None):
    """Create one frozen numerical replicate. A well selection also includes its own vehicle."""
    config = Path(config).resolve(strict=True)
    directory = Path(directory).resolve()
    recipe = read_input(config)
    if recipe["schema_version"] != 1:
        raise ValueError("Unsupported culture configuration")
    recipe = _condition(recipe, condition, override)
    data = recipe["sizes"][size]
    if (type(data["cells"]) is not int or data["cells"] < 1 or type(data["capacity"]) is not int
            or data["capacity"] < data["cells"]):
        raise ValueError("Require positive starting cells within resident capacity")
    components = config.parent
    plating = dict(recipe["plating"])
    seeds = recipe["replicates"][replicate]
    names = [*recipe["components"], *recipe["programs"][program]]
    omit = set(recipe.get("omit", ()))
    if omit - set(names):
        raise ValueError(f"Cannot omit inactive profiles {sorted(omit - set(names))}")
    names = [k for k in names if k not in omit] + list(recipe.get("add", ()))
    if len(names) != len(set(names)):
        raise ValueError("Duplicate profile in culture recipe")
    evidence = Evidence(**recipe["evidence"])
    paths = {str(config): fingerprint(config)}

    def document(label):
        path = components / (label + ".yaml")
        paths[str(path)] = fingerprint(path)
        return path

    observation = read_input(document(recipe["reporter"]))
    study = gross_study(source, drug=drug, volumes=recipe["volumes_ml"], seeds=(seeds["event_seed"],),
                        wells=wells, profiles_dir=components.parent, observation_settings=observation,
                        replication_control=True, bax_traffic=True, apoptosis_target_sites=recipe["apoptosis_target_sites"])
    if any(w.replicate != replicate for w in study.protocol.wells):
        raise ValueError("All wells must belong to the selected replicate")
    base = study.protocol
    cell_type = recipe["cell_type"]
    phenotype = next(d["phenotype"] for d in study.cell.settings["cell_definitions"] if d["name"] == cell_type)
    enable_initial_s(phenotype, document(plating.pop("origin_config")))
    study.cell.settings["overall"].update(recipe["clocks_min"])
    for label in names:
        study = study.with_profile(document(label))
    if recipe.get("spindle"):
        spindle = read_input(document(recipe["spindle"]))
        component = Profile(name=recipe["spindle"], revision=study.protocol.revision, parameters={},
                            settings={"cell_definitions": [{"name": cell_type, "phenotype": {
                                "intracellular_chemistry": {"mitosis": spindle["mitosis"]}}}]},
                            evidence=Evidence(**spindle["evidence"]))
        study = replace(study, additional_profiles=(*study.additional_profiles, component))

    scale = data["cells"] / base.plated_cells
    area = scale * base.area_um2
    side, geometry = _grid(area, recipe["geometry"])
    mesh = tuple(data["mesh_xy"])
    multiples = plating.pop("mesh_multipliers")
    multiplier = recipe.get("mesh_multiplier", 1)
    if type(multiplier) is not int or multiplier not in multiples:
        raise ValueError("Use a mesh multiplier tested by the frozen plate")
    meshes = [tuple(n * k for n in mesh) for k in multiples]
    mesh = tuple(n * multiplier for n in mesh)
    resolved, = resolve_profiles(study.cell, study.compound, study.condition, *study.additional_profiles)
    settings, _ = resolved
    full = next(d["phenotype"] for d in settings["cell_definitions"] if d["name"] == cell_type)
    directory.mkdir(parents=True)
    positions = plate(directory, phenotype=full, cell=cell_type, count=data["cells"], meshes=meshes, side=side,
                      disk=geometry is not None, seed=seeds["plate_seed"], **plating)
    protocol = _protocol(base, recipe, data, geometry, positions, area, mesh, evidence)
    columns = [*recipe["summary"]["columns"], *recipe["compound_columns"][drug]]
    if "plate_attachment" in full:
        columns.extend(recipe["plate_columns"])
    summary = SummaryPlan.read({**recipe["summary"], "columns": columns, "thresholds": [recipe["alternate_threshold"]]})
    plan = replace(study.observation, fields=tuple(_window(f, side) for f in recipe["fields"]),
                   mode="sampled_fields", evidence=evidence, summary=summary)
    inventories = {k: v for k, v in recipe["inventories"].items() if k not in recipe.get("drop_fields", ())}
    result = replace(study, protocol=protocol, observation=plan, files={**study.files, **paths},
                     inventories={**study.inventories, **inventories})
    return freeze(result, directory), data["capacity"]


def write_native(well, path):
    """Keep the input path stable across machines. Run the CLI in this directory."""
    native = yaml.safe_load(well.model.to_yaml())
    cell_positions = native["initial_conditions"]["cell_positions"]
    cell_positions["filename"] = Path(cell_positions["filename"]).relative_to(path.parent.resolve()).as_posix()
    path.write_text(yaml.safe_dump(native, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Released concentration table directory")
    parser.add_argument("output", type=Path, help="New folder containing the frozen study")
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--size", required=True)
    parser.add_argument("--replicate", required=True)
    parser.add_argument("--condition", default="medium")
    parser.add_argument("--well", dest="wells", action="append", required=True)
    parser.add_argument("--drug", required=True)
    parser.add_argument("--program", required=True)
    args = parser.parse_args()
    directory = args.output
    del args.output
    study, capacity = build(directory=directory, **vars(args))
    for well in study.resolve():
        path = directory / (well.well.name + ".yaml")
        write_native(well, path)
        print(path, well.plated_cells, well.plating_sha256, capacity)


if __name__ == "__main__":
    main()
