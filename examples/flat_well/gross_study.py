"""Resolve the Gross plate maps without reading a cell-count or phase outcome."""

import argparse
import csv
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

import yaml
from physicell.study import Exchange, ObservationPlan, ReplicateInput, Well, WellProtocol, WellStudy
from physicell.study_profiles import Evidence, Measurement, Profile, fingerprint, read_input

if __package__:
    from .au565_observations import concentrations
    from .protein_profile import INVENTORIES, bax_traffic_profile, renewal_profile, renewal_recipe
else:
    from au565_observations import concentrations
    from protein_profile import INVENTORIES, bax_traffic_profile, renewal_profile, renewal_recipe

PROFILES = Path(__file__).parent / "profiles"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10257663/"
PLATES = ("HC00701", "HC00901", "HC01301")
DRUGS = ("Gemcitabine", "Palbociclib")


def _plate_rows(path):
    with zipfile.ZipFile(path) as archive:
        strings = ["".join(s.itertext()) for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        rows = ET.fromstring(archive.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
        for i, row in enumerate(rows):
            values = {cell.attrib["r"].rstrip("0123456789"): strings[int(v.text)] if cell.get("t") == "s" else v.text
                      for cell in row if (v := cell.find("{*}v")) is not None}
            if not i:
                header = values
            elif values.get("A"):
                yield {header[k]: value for k, value in values.items() if k in header}


def assigned_wells(source, line, drug):
    if line == "AU565":
        for r in range(1, 4):
            for i, dose in enumerate(concentrations(source, drug)):
                yield Well(name=f"R{r}-T{i+1}", replicate=str(r), control=f"R{r}-T1", doses_nM={"drug": dose})
    elif line == "HCC1143" and drug == "Gemcitabine":
        for plate in PLATES:
            for row in _plate_rows(source / f"{plate}.xlsx"):
                if row["Drug1"] not in ("Untreated", drug):
                    continue
                if row["Cellline"] != line or row["Drug1ConcentrationUnits"] != "nM" or row["Drug2"] != "none":
                    raise ValueError(f"Incompatible plate map for {plate}")
                well = row["Well"]
                name = f"{plate}-{well[0]}{int(well[1:])}"
                dose = float(row["Drug1Concentration"])
                yield Well(name=name, replicate=plate, control=f"{plate}-A5" if dose else name, doses_nM={"drug": dose})
    else:
        raise ValueError("Supply an AU565 study arm or the HCC1143 gemcitabine maps")


def _evidence(line, drug, status, method, uncertainty):
    return Evidence(status=status, source=PAPER, condition=f"{line} reporter derivative, {drug}",
                    method=method, uncertainty=uncertainty, conversion="nM to mM at model resolution, minutes from plating")


def _unmeasured(line, drug):
    evidence = _evidence(line, drug, "unknown", "Independent measurement required", "Unknown")
    missing = {
        "attachment": ("Viable attached cells from plating to treatment", "well", "cells"),
        "initial_state": ("Molecular pools and phase ages at plating", "cell", "fmol and min"),
        "vehicle": ("Untreated lifetimes including competing causes of loss", "cell", "min"),
        "permeability": ("Matched intracellular and bath parent during uptake and washout", "membrane", "um/min"),
        "entry": ("Kinase activities and timed origin firing after withdrawal", "nucleus", "1/(mM min)"),
        "execution": ("Irreversible loss of viability following cleavage", "cell", "min"),
        "reporter": ("Plate-specific ratio mapping, four field locations and reporter delay", "image", "ratio and min"),
        "fill": ("Actual working volume", "well", "mL"),
        "target": ("Target occupancy during exposure and washout", "cell", "fraction"),
    }
    if drug == "Gemcitabine":
        missing.update(activation_pools=("Phosphorylated intermediates and active RNR", "cytosol", "fmol"),
                       fork_response=("Fork stop, restart, new origins and residual loci", "DNA", "sites and bp"),
                       clearance=("Cellular and extracellular breakdown products", "cell and medium", "fmol"))
    if line == "AU565":
        missing["genotype"] = ("Reporter derivative TP53 status and p21 induction", "cell", "genotype and fmol")
    return {key: Measurement(quantity=label, compartment=where, units=units, evidence=evidence)
            for key, (label, where, units) in missing.items()}


def gross_study(source, *, line="AU565", drug="Gemcitabine", seeds=(17,), wells=(), volumes=None,
                methods_cadence=False, holdouts=(), plating_cells=None, replicate_inputs=None,
                pre_dose_nM=None, dosing_recipe=None, refresh_recipe=None, source_files=None, observation_settings=None,
                dosing_fraction=1, refresh_fraction=1, apoptosis_target_sites=None, cell_profile=None,
                protein_renewal=False, replication_control=False, bax_traffic=False, profiles_dir=PROFILES):
    """Create an explicitly provisional transfer study using the released physical assignments."""
    source = Path(source).resolve()
    names = ["concentrations.csv"] if line == "AU565" else [f"{p}.xlsx" for p in PLATES]
    files = {str((source / name).resolve()): fingerprint(source / name) for name in names}
    profiles_dir = Path(profiles_dir).resolve()
    components = profiles_dir / "components"
    positions = None
    protocol_path = components / "gross.yaml"
    files[str(protocol_path)] = fingerprint(protocol_path)
    inputs = read_input(protocol_path)
    protocol_inputs = inputs["protocol"]
    plated_cells = protocol_inputs["plated_cells"]
    seeding = "synthetic seed distribution"
    if plating_cells is not None:
        path = Path(plating_cells).resolve(strict=True)
        positions = str(path)
        files[positions] = fingerprint(path)
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.reader(stream)
            if next(rows, [])[:4] != ["x", "y", "z", "type"]:
                raise ValueError("Plating CSV must begin with x,y,z,type")
            plated_cells = sum(bool(row) for row in rows)
        if not plated_cells:
            raise ValueError("Plating CSV must contain at least one cell")
        seeding = "user-supplied seed distribution at plating"
    selected = list(assigned_wells(source, line, drug))
    if wells:
        requested = set(wells)
        if requested - {w.name for w in selected}:
            raise ValueError("Unknown well selection")
        requested.update(w.control for w in selected if w.name in requested)
        selected = [w for w in selected if w.name in requested]
    changes = [protocol_inputs["treatment_min"], *inputs["refresh_min"][line]]
    protein_renewal = protein_renewal or replication_control
    if protein_renewal and cell_profile is not None:
        raise ValueError("Choose a custom cell profile or the synthetic protein renewal profile")
    for enabled, component in ((protein_renewal, "renewal"), (replication_control, "replication-control"),
                               (bax_traffic, "bax-traffic")):
        if enabled:
            path = components / f"{component}.yaml"
            files[str(path)] = fingerprint(path)
    if protein_renewal and pre_dose_nM is None:
        pre_dose_nM = renewal_recipe(dosing=False, components=components)
    default_recipe = renewal_recipe(dosing=True, components=components) if protein_renewal else inputs["fresh_nM"]
    if refresh_recipe is not None and len(changes) < 2:
        raise ValueError("A refresh recipe requires a declared refresh exchange")
    recipes = [dosing_recipe if dosing_recipe is not None else default_recipe]
    recipes.extend((refresh_recipe if refresh_recipe is not None else default_recipe) for _ in changes[1:])
    if any(not isinstance(recipe, Mapping) or not recipe for recipe in recipes):
        raise ValueError("Dosing and refresh recipes must be nonempty substrate mappings")
    fractions = [dosing_fraction, *([refresh_fraction] * (len(changes) - 1))]
    exchanges = tuple(Exchange(time_min=t, fraction=fraction, fresh_nM=dict(recipe))
                      for t, fraction, recipe in zip(changes, fractions, recipes, strict=True))
    protocol_inputs.update(plated_cells=plated_cells, mesh_xy=tuple(protocol_inputs["mesh_xy"]),
                           volumes_ml=tuple(protocol_inputs["volumes_ml"] if volumes is None else volumes))
    protocol = WellProtocol(name=f"Gross-{line}-{drug}", revision="1", **protocol_inputs, positions=positions,
        exchanges=exchanges, wells=tuple(selected), initial_nM=pre_dose_nM,
        replicate_inputs=replicate_inputs or {},
        evidence=_evidence(line, drug, "estimated", "Methods and released plate assignments",
                           f"Equal-area square, unmeasured fill, synthetic mitogen and {seeding}"))
    plan = inputs["observation"]
    if methods_cadence:
        plan["interval_min"] = inputs["methods_interval_min"][line]
    plan.update(revision="1", holdouts=tuple(holdouts), evidence=asdict(_evidence(line, drug, "transferred",
        "Whole-well phase proxy at source times, initial cell count immediately before dose",
        "Images start after addition. Optical calibration and field locations unresolved. "
        "HCC1143 methods say 120 minutes, released tables have 30-minute timestamps.")))
    observation = ObservationPlan.read({**plan, **(observation_settings or {})})

    def profile(name):
        path = profiles_dir / f"{name}.yaml"
        files[str(path)] = fingerprint(path)
        return Profile.read(read_input(path))

    if cell_profile is None:
        cell = profile("epithelial")
        if protein_renewal:
            cell = renewal_profile(cell, sustained=True, replication_control=replication_control,
                                   components=components)
    else:
        path = Path(cell_profile).resolve(strict=True)
        files[str(path)] = fingerprint(path)
        cell = Profile.read(read_input(path))
        if not any(definition["name"] == "epithelial" for definition in cell.settings.get("cell_definitions", [])):
            raise ValueError("The Gross compound profiles require an epithelial cell definition")
    if bax_traffic:
        cell = bax_traffic_profile(cell, components=components)
    if apoptosis_target_sites is not None:
        if type(apoptosis_target_sites) is not int or not 1 <= apoptosis_target_sites <= 2**24:
            raise ValueError("Synthetic apoptosis target requires an integer site count from 1 to 2^24")
        epithelial = next(d for d in cell.settings["cell_definitions"] if d["name"] == "epithelial")
        apoptosis = epithelial.get("phenotype", {}).get("intracellular_chemistry", {}).get("intrinsic_apoptosis")
        if apoptosis is None:
            raise ValueError("The epithelial cell profile must define intrinsic_apoptosis to enable execution")
        apoptosis.update(mode="last_site_cleavage", target_sites=apoptosis_target_sites)
    condition = profile(drug.lower() + "-numerical")
    missing = _unmeasured(line, drug)
    evidence = _evidence(line, drug, "unknown", "Independent measurement required", "Unknown")
    if protein_renewal:
        missing["translation"] = Measurement(quantity="Translation capacity", compartment="cell",
                                             units="fmol_residues/min", evidence=evidence)
    if replication_control:
        missing["mcm_loading"] = Measurement(quantity="Helicase loading", compartment="nucleus",
                                             units="fmol/min", evidence=evidence)
        missing["chk1_activation"] = Measurement(quantity="CHK1 activation", compartment="nucleus",
                                                 units="1/min", evidence=evidence)
    if bax_traffic:
        missing["bax_assembly"] = Measurement(quantity="BAX association", compartment="mitochondrial membrane",
            units="1/(mM min)", evidence=evidence)
    condition = replace(condition, name=f"{line}-{drug}-unverified", parameters={**condition.parameters, **missing})
    files.update(source_files or {})
    return WellStudy(protocol=protocol, cell=cell, compound=profile(drug.lower()), condition=condition,
                     observation=observation, seeds=tuple(seeds),
                     inventories=INVENTORIES if protein_renewal else {"drug": "drug"}, input_root=source,
                     files=files)


def _read_recipe(path):
    if path is None:
        return None, {}
    path = Path(path).resolve(strict=True)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Recipe file must contain a substrate-to-nM mapping: {path}")
    return data, {str(path): fingerprint(path)}


def _read_replicate_inputs(path):
    if path is None:
        return None, {}
    path = Path(path).resolve(strict=True)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Replicate input file must contain a replicate mapping: {path}")
    values = data.get("replicate_inputs", data)
    if not isinstance(values, dict):
        raise ValueError("replicate_inputs must map replicate IDs to positions and seeds")
    result = {}
    for replicate, entry in values.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Replicate {replicate} needs a mapping")
        entry = dict(entry)
        if entry.get("positions") is not None:
            positions = Path(entry["positions"])
            entry["positions"] = str((path.parent / positions).resolve(strict=True) if not positions.is_absolute()
                                     else positions.resolve(strict=True))
        result[str(replicate)] = ReplicateInput.read(entry)
    return result, {str(path): fingerprint(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--line", choices=("AU565", "HCC1143"), default="AU565")
    parser.add_argument("--drug", choices=DRUGS, default="Gemcitabine")
    parser.add_argument("--well", action="append", help="Include this well and its matched control")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--plating-cells", type=Path, help="CSV with one row per cell at time zero, 24 hours before dosing")
    parser.add_argument("--observation", type=Path, help="YAML observation overrides, including sampled fields")
    parser.add_argument("--replicate-inputs", type=Path,
                        help="YAML mapping replicate IDs to optional positions CSV paths and seed lists")
    parser.add_argument("--pre-dose-recipe", type=Path, help="YAML mapping every substrate to its plating concentration in nM")
    parser.add_argument("--dosing-recipe", type=Path, help="YAML mapping every substrate to its fresh dosing concentration in nM")
    parser.add_argument("--refresh-recipe", type=Path, help="YAML mapping every substrate to its fresh refresh concentration in nM")
    parser.add_argument("--dosing-fraction", type=float, default=1,
                        help="Fraction of the bath replaced at dosing (default: 1)")
    parser.add_argument("--refresh-fraction", type=float, default=1,
                        help="Fraction of the bath replaced at refresh (default: 1)")
    parser.add_argument("--profiles-dir", type=Path, default=PROFILES,
                        help="Directory of cell, compound and numerical profiles with optional components/")
    parser.add_argument("--add-profile", action="append", type=Path, default=[],
                        help="Apply an additional versioned settings profile. Repeat in application order.")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--cell-profile", type=Path, help="Use a model-authored cell profile for every selected well")
    profiles.add_argument("--protein-renewal", action="store_true",
                          help="Use the synthetic resource-coupled epithelial profile and complete medium recipes")
    profiles.add_argument("--replication-control", action="store_true",
                          help="Include protein renewal, MCM loading and suppression of new origin firing by CHK1")
    parser.add_argument("--bax-traffic", action="store_true",
                        help="Add reversible mitochondrial BAX recruitment and conduct through whole pores")
    parser.add_argument("--apoptosis-target-sites", type=int,
                        help="Enable the synthetic last-site cleavage death model with this many essential sites")
    parser.add_argument("--methods-cadence", action="store_true")
    parser.add_argument("--run-diagnostic", action="store_true", help="Explicitly run the synthetic transfer model")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--temporary-snapshots", type=Path, metavar="DIR",
                        help="Use scratch for frames and discard them after analysis. Keep events and tables.")
    parser.add_argument("--backend")
    parser.add_argument("--revision")
    parser.add_argument("--capacity", type=int, default=250000)
    args = parser.parse_args()
    pre_dose, pre_dose_files = _read_recipe(args.pre_dose_recipe)
    dosing, dosing_files = _read_recipe(args.dosing_recipe)
    refresh, refresh_files = _read_recipe(args.refresh_recipe)
    replicate_inputs, replicate_files = _read_replicate_inputs(args.replicate_inputs)
    observation = None
    if args.observation:
        path = args.observation.resolve(strict=True)
        observation = read_input(path)
        observation = observation.get("observation", observation)
        replicate_files[str(path)] = fingerprint(path)
    study = gross_study(args.source, line=args.line, drug=args.drug, seeds=args.seed or (17,),
                        wells=args.well, methods_cadence=args.methods_cadence, plating_cells=args.plating_cells,
                        observation_settings=observation,
                        replicate_inputs=replicate_inputs, pre_dose_nM=pre_dose, dosing_recipe=dosing,
                        refresh_recipe=refresh, source_files={**pre_dose_files, **dosing_files, **refresh_files,
                                                              **replicate_files},
                        dosing_fraction=args.dosing_fraction, refresh_fraction=args.refresh_fraction,
                        apoptosis_target_sites=args.apoptosis_target_sites, cell_profile=args.cell_profile,
                        protein_renewal=args.protein_renewal, replication_control=args.replication_control,
                        bax_traffic=args.bax_traffic, profiles_dir=args.profiles_dir)
    for path in args.add_profile:
        study = study.with_profile(path)
    if args.run_diagnostic:
        if not (args.executable and args.backend and args.revision):
            parser.error("Record the executable, backend and revision")
        print(study.run(args.output, executable=args.executable, backend=args.backend, revision=args.revision,
                        capacity=args.capacity, diagnostic=True, temporary_snapshots=args.temporary_snapshots))
    else:
        settings = asdict(study)
        settings.pop("input_root")
        settings["input_sha256"] = settings.pop("files")
        with args.output.open("x") as stream:
            yaml.safe_dump({"schema_version": 1, **settings}, stream, sort_keys=False)
        print(f"{len(study.protocol.wells)} assignments. Biological predictions remain open.")


if __name__ == "__main__":
    main()
