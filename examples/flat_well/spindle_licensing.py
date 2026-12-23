"""Apply the spindle controls to a licensed multi-generation study using the existing well runner."""

from dataclasses import replace
from pathlib import Path

from physicell.study_profiles import Profile, fingerprint, read_input

if __package__:
    from .assay_case import HERE
    from .reentry_study import schedules
else:
    from assay_case import HERE
    from reentry_study import schedules

CONFIG = HERE / "profiles/components/mitotic-licensing.yaml"


def challenges(path=CONFIG):
    c = read_input(path)
    study, capacity = next((s, n) for label, s, n in schedules() if label == c["schedule"])
    obs = replace(study.observation, cell_readouts=(*study.observation.cell_readouts, *c["readouts"]))
    for name, changes in c["arms"].items():
        block = dict(mitosis={**c["mitosis"], **changes})
        cell = dict(name=c["cell_type"], phenotype=dict(intracellular_chemistry=block))
        profile = Profile.read(dict(name=name, revision="1", evidence=c["evidence"],
                                    settings=dict(cell_definitions=[cell])))
        yield name, replace(study, observation=obs, additional_profiles=(*study.additional_profiles, profile),
                            files={**study.files, str(path): fingerprint(path)}), capacity


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    args = parser.parse_args()
    for name, study, capacity in challenges(args.config):
        study.run(args.output / name, executable=args.executable, backend=args.backend,
                  revision=fingerprint(args.executable), capacity=capacity,
                  diagnostic=True, temporary_snapshots=args.temporary_snapshots)
