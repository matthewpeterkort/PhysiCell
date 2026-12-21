"""Separate geometry, mechanics and signaling in synthetic counterparts of Ferrick et al. Figure 2."""

import argparse
import csv
import itertools
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean

from physicell.study import Exchange, WellStudy
from physicell.study_profiles import fingerprint, read_input
from physicell.well_observations import write_rows

PROFILE = Path(__file__).parent / "profiles/components/density.yaml"


def density_study(directory, *, spacing, repulsion, mitogen, yap, contact_inhibition=False):
    reference = WellStudy.from_yaml(Path(__file__).with_name("study.yaml"))
    directory.mkdir(parents=True)
    positions = directory / "positions.csv"
    grid = tuple(itertools.product((-1, 0, 1), repeat=2))
    center = math.sqrt(reference.protocol.area_um2) / 2
    with positions.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z", "type"))
        for x, y in grid:
            writer.writerow((center + spacing*x, center + spacing*y, 0, "epithelial"))
    settings = reference.cell.settings
    settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = mitogen / 1e6
    phenotype = settings["cell_definitions"][0]["phenotype"]
    phenotype["mechanics"] = {"cell_cell_repulsion_strength": repulsion, "cell_cell_adhesion_strength": 0}
    chemistry = phenotype["intracellular_chemistry"]
    inputs = read_input(PROFILE)
    active = {"name": "active_YAP_TEAD", "initial_fmol": yap}
    chemistry["species"].extend([active, inputs["receptor"]])
    if contact_inhibition:
        active["inventory"] = {"YAP": 1}
        chemistry["species"].append(inputs["contact"]["inactive"])
        chemistry["reactions"].extend(inputs["contact"]["reactions"])
    chemistry["reactions"].extend(inputs["reactions"])
    cyclin = next(r for r in chemistry["reactions"] if r["name"] == "D_CDK_production")
    cyclin["regulators"].append(inputs["cyclin_regulator"])
    protocol = replace(reference.protocol, name="density-mitogen", plated_cells=len(grid), positions=str(positions.resolve()),
        treatment_min=0, end_min=inputs["end_min"], wells=reference.protocol.wells[:1],
        exchanges=(Exchange(time_min=0, fresh_nM={"drug": "dose", "mitogen": mitogen}, fraction=1),),
        evidence=replace(reference.protocol.evidence, source="https://www.nature.com/articles/s42003-026-09590-2",
                         method="Synthetic TEAD-dependent receptor expression. No assumed density-to-YAP law."))
    plan = replace(reference.observation, holdouts=(), density=inputs["density"],
                   cell_readouts=("chemical_pool_cyclin_D_CDK46", "chemical_pool_p27", "chemical_pool_phospho_Rb",
                                  "chemical_pool_mitogen_receptor", "current_phase", "total_volume"))
    if contact_inhibition:
        plan = replace(plan, cell_readouts=(*plan.cell_readouts, "membrane_contacts", "chemical_pool_active_YAP_TEAD",
                                           "chemical_pool_phospho_YAP"))
        protocol = replace(protocol, evidence=replace(protocol.evidence,
            method="Synthetic contact-dependent phosphorylation competing with YAP reactivation"))
    return replace(reference, protocol=protocol, observation=plan, files={**reference.files, str(PROFILE.resolve()): fingerprint(PROFILE)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    summary = []
    inputs = read_input(PROFILE)
    cases = itertools.product(inputs["spacing_um"], inputs["repulsion"], inputs["mitogen_nM"],
                              inputs["yap_fmol_and_contact"])
    for i, (d, k, m, (y, responds)) in enumerate(cases):
        folder = args.output / str(i)
        study = density_study(folder, spacing=d, repulsion=k, mitogen=m, yap=y, contact_inhibition=responds)
        run = folder / "run"
        study.run(run, executable=args.executable, backend=args.backend, revision=args.revision, capacity=32,
                  diagnostic=True)
        case = run / next(study.resolve()).key
        with (case / "density.csv").open() as stream:
            density = {(float(r["time_min"]), int(r["cell_id"])): r for r in csv.DictReader(stream)}
        with (case / "cell_readouts.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if float(r["time"]) == study.protocol.end_min and int(r["ID"]) == 4]
        center = density[0, 4]
        last = density.get((study.protocol.end_min, 4), {})
        if responds:
            for row in rows:
                total = float(row["chemical_pool_active_YAP_TEAD"]) + float(row["chemical_pool_phospho_YAP"])
                if not math.isclose(total, y, rel_tol=1e-5):
                    raise ValueError("YAP inventory changed")
        summary.append({"contact_inhibition": responds, "spacing_um": d, "repulsion": k, "mitogen_nM": m, "YAP_TEAD_fmol": y,
                        "coverage_at_0": center["coverage"], "touching_at_0": center["touching_cells"],
                        "pressure_at_5": density[5, 4]["pressure"], f"coverage_at_{study.protocol.end_min:g}": last.get("coverage"),
                        **{name: mean(float(r["chemical_pool_" + name]) for r in rows) if rows else math.nan
                           for name in ("cyclin_D_CDK46", "p27", "phospho_Rb", "mitogen_receptor")}})
    write_rows(args.output / "spacing.csv", summary)


if __name__ == "__main__":
    main()
