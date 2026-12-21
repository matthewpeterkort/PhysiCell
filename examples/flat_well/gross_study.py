"""Resolve the Gross plate maps without reading a cell-count or phase outcome."""

import argparse
import csv
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import yaml
from au565_observations import concentrations
from physicell.study import Exchange, ObservationPlan, Well, WellProtocol, WellStudy
from physicell.study_profiles import Evidence, Measurement, Profile, fingerprint, read_input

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


def gross_study(source, *, line="AU565", drug="Gemcitabine", seeds=(17,), wells=(), volumes=(0.8, 1.0),
                methods_cadence=False, holdouts=(), plating_cells=None, apoptosis_target_sites=None):
    """Create an explicitly provisional transfer study using the released physical assignments."""
    source = Path(source).resolve()
    names = ["concentrations.csv"] if line == "AU565" else [f"{p}.xlsx" for p in PLATES]
    files = {name: fingerprint(source / name) for name in names}
    positions = None
    plated_cells = 25000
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
    changes = [1440, 4320] if line == "AU565" else [1440]
    exchanges = tuple(Exchange(time_min=t, fraction=1, fresh_nM={"drug": "dose", "mitogen": 40}) for t in changes)
    protocol = WellProtocol(name=f"Gross-{line}-{drug}", revision="1", area_um2=1.9e8,
        plated_cells=plated_cells, positions=positions,
        volumes_ml=tuple(volumes), mesh_xy=(28, 28), treatment_min=1440, end_min=7200,
        exchanges=exchanges, wells=tuple(selected),
        evidence=_evidence(line, drug, "estimated", "Methods and released plate assignments",
                           f"Equal-area square, unmeasured fill, synthetic mitogen and {seeding}"))
    interval = 120 if line == "HCC1143" and methods_cadence else 30
    observation = ObservationPlan(revision="1", interval_min=interval, phase_codes={"G1": 4, "S": 10, "G2": 12, "M": 13},
        bins={"g1": ("G1",), "sg2": ("S", "G2", "M")}, metrics=("relative_population", "sg2_fraction"),
        holdouts=tuple(holdouts), daughter_followup={"latest_birth_min": 47*60, "age_min": 48*60},
        evidence=_evidence(line, drug, "transferred",
            "Whole-well phase proxy at source times, initial cell count immediately before dose",
            "Images start after addition. Optical calibration and field locations unresolved. "
            "HCC1143 methods say 120 minutes, released tables have 30-minute timestamps."))
    def profile(name):
        return Profile.read(read_input(PROFILES / f"{name}.yaml"))

    cell = profile("epithelial")
    if apoptosis_target_sites is not None:
        if type(apoptosis_target_sites) is not int or not 1 <= apoptosis_target_sites <= 2**24:
            raise ValueError("Synthetic apoptosis target requires an integer site count from 1 to 2^24")
        phenotype = cell.settings["cell_definitions"][0]["phenotype"]
        phenotype["intracellular_chemistry"]["intrinsic_apoptosis"].update(
            mode="last_site_cleavage", target_sites=apoptosis_target_sites)
    condition = profile(drug.lower() + "-numerical")
    condition = replace(condition, name=f"{line}-{drug}-unverified",
        parameters={**condition.parameters, **_unmeasured(line, drug)})
    return WellStudy(protocol=protocol, cell=cell, compound=profile(drug.lower()), condition=condition,
                     observation=observation, seeds=tuple(seeds), inventories={"drug": "drug"}, input_root=source,
                     files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--line", choices=("AU565", "HCC1143"), default="AU565")
    parser.add_argument("--drug", choices=DRUGS, default="Gemcitabine")
    parser.add_argument("--well", action="append", help="Include this well and its matched control")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--plating-cells", type=Path, help="CSV with one row per cell at time zero, 24 hours before dosing")
    parser.add_argument("--apoptosis-target-sites", type=int,
                        help="Enable the synthetic last-site cleavage death model with this many essential sites")
    parser.add_argument("--methods-cadence", action="store_true")
    parser.add_argument("--run-diagnostic", action="store_true", help="Explicitly run the synthetic transfer model")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--backend")
    parser.add_argument("--revision")
    parser.add_argument("--capacity", type=int, default=250000)
    args = parser.parse_args()
    study = gross_study(args.source, line=args.line, drug=args.drug, seeds=args.seed or (17,),
                        wells=args.well, methods_cadence=args.methods_cadence, plating_cells=args.plating_cells,
                        apoptosis_target_sites=args.apoptosis_target_sites)
    if args.run_diagnostic:
        if not (args.executable and args.backend and args.revision):
            parser.error("Record the executable, backend and revision")
        print(study.run(args.output, executable=args.executable, backend=args.backend, revision=args.revision,
                        capacity=args.capacity, diagnostic=True))
    else:
        settings = asdict(study)
        settings.pop("input_root")
        settings.pop("files")
        with args.output.open("x") as stream:
            yaml.safe_dump({"schema_version": 1, **settings}, stream, sort_keys=False)
        print(f"{len(study.protocol.wells)} assignments. Biological predictions remain open.")


if __name__ == "__main__":
    main()
