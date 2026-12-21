"""Separate geometry, mechanics and signaling in synthetic counterparts of Ferrick et al. Figure 2."""

import argparse
import csv
import itertools
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean

from physicell.study import Exchange, WellStudy
from physicell.well_observations import write_rows


def density_study(directory, *, spacing, repulsion, mitogen, yap, contact_inhibition=False):
    reference = WellStudy.from_yaml(Path(__file__).with_name("study.yaml"))
    directory.mkdir(parents=True)
    positions = directory / "positions.csv"
    with positions.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z", "type"))
        for x, y in itertools.product((-1, 0, 1), repeat=2):
            writer.writerow((50 + spacing*x, 50 + spacing*y, 0, "epithelial"))
    settings = reference.cell.settings
    settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = mitogen / 1e6
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": repulsion, "cell_cell_adhesion_strength": 0}
    chemistry = phenotype["intracellular_chemistry"]
    chemistry["species"].extend([{"name": "active_YAP_TEAD", "initial_fmol": yap},
                                 {"name": "mitogen_receptor", "initial_fmol": 0.00003}])
    if contact_inhibition:
        # Effective contact-dependent Hippo phosphorylation is a separate
        # hypothesis. It is never inferred from pressure or nuclear density.
        chemistry["species"][-2]["inventory"] = {"YAP": 1}
        chemistry["species"].append({"name": "phospho_YAP", "inventory": {"YAP": 1}})
        chemistry["reactions"].extend([
            {"name": "contact_dependent_inactivation", "law": "first_order", "driver": "active_YAP_TEAD",
             "rate": 0.1, "reactants": {"active_YAP_TEAD": 1}, "products": {"phospho_YAP": 1},
             "regulators": [{"source": "membrane_contacts", "effect": "activate",
                             "half": 2, "units": "cells", "hill": 1}]},
            {"name": "YAP_reactivation", "law": "first_order", "driver": "phospho_YAP",
             "rate": 0.01, "reactants": {"phospho_YAP": 1}, "products": {"active_YAP_TEAD": 1}},
        ])
    chemistry["reactions"].extend([
        {"name": "TEAD_receptor_production", "rate": 0.000002, "external": True, "products": {"mitogen_receptor": 1},
         "regulators": [{"source": "species", "name": "active_YAP_TEAD", "effect": "activate",
                         "half": 0.00002, "units": "mM", "hill": 1}]},
        {"name": "receptor_turnover", "law": "first_order", "driver": "mitogen_receptor",
         "rate": 0.01, "external": True, "reactants": {"mitogen_receptor": 1}},
        {"name": "p27_removal", "law": "first_order", "driver": "p27", "rate": 0.05, "external": True,
         "reactants": {"p27": 1}, "regulators": [
             {"source": "species", "name": "mitogen_receptor", "effect": "activate",
              "half": 0.000012, "units": "mM", "hill": 1},
             {"source": "substrate", "name": "mitogen", "effect": "activate",
              "half": 0.00001, "units": "mM", "hill": 1}]},
    ])
    cyclin = next(r for r in chemistry["reactions"] if r["name"] == "D_CDK_production")
    cyclin["regulators"].append({"source": "species", "name": "mitogen_receptor",
                                 "effect": "activate", "half": 0.000012, "units": "mM", "hill": 1})
    protocol = replace(reference.protocol, name="density-mitogen", plated_cells=9, positions=str(positions.resolve()),
        treatment_min=0, end_min=60, wells=reference.protocol.wells[:1],
        exchanges=(Exchange(time_min=0, fresh_nM={"drug": "dose", "mitogen": mitogen}, fraction=1),),
        evidence=replace(reference.protocol.evidence, source="https://www.nature.com/articles/s42003-026-09590-2",
                         method="Synthetic TEAD-dependent receptor expression. No assumed density-to-YAP law."))
    plan = replace(reference.observation, holdouts=(), density={"radius_um": 32, "pixel_um": 0.5},
                   cell_readouts=("chemical_pool_cyclin_D_CDK46", "chemical_pool_p27", "chemical_pool_phospho_Rb",
                                  "chemical_pool_mitogen_receptor", "current_phase", "total_volume"))
    if contact_inhibition:
        plan = replace(plan, cell_readouts=(*plan.cell_readouts, "membrane_contacts", "chemical_pool_active_YAP_TEAD",
                                           "chemical_pool_phospho_YAP"))
        protocol = replace(protocol, evidence=replace(protocol.evidence,
            method="Synthetic contact-dependent phosphorylation competing with YAP reactivation"))
    return replace(reference, protocol=protocol, observation=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    summary = []
    conditions = ((0, False), (0.0002, False), (0.0002, True))
    for i, (d, k, m, (y, responds)) in enumerate(itertools.product((15, 25), (1, 10), (2, 40), conditions)):
        folder = args.output / str(i)
        study = density_study(folder, spacing=d, repulsion=k, mitogen=m, yap=y, contact_inhibition=responds)
        run = folder / "run"
        study.run(run, executable=args.executable, backend=args.backend, revision=args.revision, capacity=32,
                  diagnostic=True)
        case = run / next(study.resolve()).key
        with (case / "density.csv").open() as stream:
            density = {(float(r["time_min"]), int(r["cell_id"])): r for r in csv.DictReader(stream)}
        with (case / "cell_readouts.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if float(r["time"]) == 60 and int(r["ID"]) == 4]
        center = density[0, 4]
        last = density.get((60, 4), {})
        if responds:
            for row in rows:
                total = float(row["chemical_pool_active_YAP_TEAD"]) + float(row["chemical_pool_phospho_YAP"])
                if not math.isclose(total, y, rel_tol=1e-5):
                    raise ValueError("YAP inventory changed")
        summary.append({"contact_inhibition": responds, "spacing_um": d, "repulsion": k, "mitogen_nM": m, "YAP_TEAD_fmol": y,
                        "coverage_at_0": center["coverage"], "touching_at_0": center["touching_cells"],
                        "pressure_at_5": density[5, 4]["pressure"], "coverage_at_60": last.get("coverage"),
                        **{name: mean(float(r["chemical_pool_" + name]) for r in rows) if rows else math.nan
                           for name in ("cyclin_D_CDK46", "p27", "phospho_Rb", "mitogen_receptor")}})
    write_rows(args.output / "spacing.csv", summary)


if __name__ == "__main__":
    main()
