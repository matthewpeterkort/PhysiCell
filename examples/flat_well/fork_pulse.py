"""Apply the Jones et al. exposure and washout to a labeled synthetic S-phase cohort."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from physicell.microscopy import labeled_forks
from physicell.study import Exchange, WellStudy
from physicell.well_observations import write_rows


def pulse_study():
    source = Path(__file__).with_name("study.yaml")
    study = WellStudy.from_yaml(source)
    evidence = replace(study.protocol.evidence, source="https://pmc.ncbi.nlm.nih.gov/articles/PMC4185294/",
        method="Figure 1D exposure and 24 h recovery. Synthetic well geometry and an initially active S cell.",
        uncertainty="No matched line kinetics, fork-to-fiber detection model or measured medium volume")
    protocol = replace(study.protocol, name="Jones-2h-recovery", evidence=evidence, positions=None, plated_cells=1,
        treatment_min=0, end_min=1560,
        exchanges=(Exchange(time_min=0, fraction=1, fresh_nM={"mitogen": 40, "drug": "dose"}),
                   Exchange(time_min=120, fraction=1, fresh_nM={"mitogen": 40, "drug": 0})),
        wells=(study.protocol.wells[0], replace(study.protocol.wells[1], doses_nM={"drug": 2000})))
    condition = replace(study.condition, settings={"cell_definitions": [
        {"name": "epithelial", "phenotype": {"cycle": {"initial_phase": 1}, "intracellular_chemistry": {"substeps": 1}}}
    ]}, replaces=("/cell_definitions/epithelial/phenotype/cycle/initial_phase",
                  "/cell_definitions/epithelial/phenotype/intracellular_chemistry/substeps"))
    observation = replace(study.observation, fields=(), density=None, interval_min=1, holdouts=(),
                          cell_readouts=(*study.observation.cell_readouts, "collapsed_forks", "completed_forks"))
    return replace(study, protocol=protocol, condition=condition, observation=observation)


def cohort(root, study):
    for case in study.resolve():
        with (root / case.key / "cell_readouts.csv").open(newline="") as stream:
            frames = (row for row in csv.DictReader(stream) if row["ID"] == "0")
            for row in labeled_forks(frames, substep_min=1):
                yield {"well": case.well.name, "minutes_after_release": row["time_min"] - 120, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--backend", required=True)
    args = parser.parse_args()
    study = pulse_study()
    study.run(args.output, executable=args.executable, backend=args.backend, revision=args.revision,
              capacity=32, diagnostic=True)
    write_rows(args.output / "labeled.csv", cohort(args.output, study))


if __name__ == "__main__":
    main()
