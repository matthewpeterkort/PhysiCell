"""Apply early or late feedback interruption to an otherwise identical restoration."""

import argparse
from dataclasses import replace
from pathlib import Path

from physicell.study import Exchange, WellStudy
from physicell.study_profiles import fingerprint, read_input


def rechallenge(config, arm, time, *, isolate=False):
    path = Path(config).resolve()
    recipe = read_input(path)
    settings = recipe["arms"][arm]
    study = WellStudy.from_yaml(path.parent / recipe["study"])
    for profile in settings["profiles"]:
        study = study.with_profile(path.parent / profile)
    if isolate:
        if "isolate" not in settings:
            raise ValueError("No isolation control for this arm")
        study = study.with_profile(path.parent / settings["isolate"])
    p = study.protocol
    baseline = settings["baseline"]
    switches = settings["release"]
    if (time not in recipe["interruption_min"] or not p.treatment_min <= time < p.end_min
            or not switches or any(baseline[key] != 0 for key in switches)):
        raise ValueError("Select a declared interruption and initially inactive switches")
    changes = []
    for at in sorted({p.treatment_min, time}):
        inputs = {name: "dose" if at == time and name in switches else value for name, value in baseline.items()}
        changes.append(Exchange(time_min=at, fraction=1, fresh_nM=inputs))
    wells = tuple(replace(w, doses_nM=dict.fromkeys(switches, 0) if w.control == w.name else switches)
                  for w in p.wells)
    protocol = replace(p, exchanges=tuple(changes), wells=wells,
                       initial_nM={name: recipe["initial_nM"][name] for name in baseline})
    obs = replace(study.observation, cell_readouts=(*study.observation.cell_readouts, *settings["readouts"]))
    return replace(study, protocol=protocol, observation=obs, files={**study.files, str(path): fingerprint(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".yaml"))
    parser.add_argument("--arm", required=True)
    parser.add_argument("--time", required=True, type=float)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    parser.add_argument("--isolate", action="store_true", help="Apply the declared competing-pathway control")
    args = parser.parse_args()
    study = rechallenge(args.config, args.arm, args.time, isolate=args.isolate)
    study.run(args.output, executable=args.executable, backend=args.backend, revision=fingerprint(args.executable),
              capacity=read_input(args.config)["capacity"], diagnostic=True, temporary_snapshots=args.temporary_snapshots)


if __name__ == "__main__":
    main()
