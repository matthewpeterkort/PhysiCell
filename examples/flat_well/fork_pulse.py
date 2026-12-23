"""Apply the Jones et al. exposure and washout to a labeled synthetic S-phase cohort."""

from pathlib import Path

from physicell.experiments.arguments import study_parser
from physicell.microscopy import labeled_forks
from physicell.study import WellStudy
from physicell.well_observations import read_rows, write_rows


def pulse_study():
    return WellStudy.from_yaml(Path(__file__).parent / "profiles/components/fork-pulse.yaml")


def cohort(root, study):
    for case in study.resolve():
        frames = (row for row in read_rows(root / case.key / "cell_readouts.csv") if row["ID"] == "0")
        for row in labeled_forks(frames, substep_min=1):
            yield {"well": case.well.name, "minutes_after_release": row["time_min"] - study.protocol.exchanges[-1].time_min, **row}


def main():
    args = study_parser(__doc__).parse_args()
    study = pulse_study()
    study.run(args.output, executable=args.executable, backend=args.backend, revision=args.revision,
              capacity=32, diagnostic=True)
    write_rows(args.output / "labeled.csv", cohort(args.output, study))


if __name__ == "__main__":
    main()
