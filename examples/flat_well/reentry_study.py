"""Withdraw, pulse or restore mitogen in the same G1 culture. Keep censoring in the output."""

import argparse
from dataclasses import replace
from pathlib import Path

from physicell.study import Exchange, Well, WellStudy
from physicell.study_profiles import fingerprint, read_input
from physicell.well_observations import write_rows

if __package__:
    from .assay_case import HERE, records
else:
    from assay_case import HERE, records

CONFIG = HERE / "profiles/components/reentry-controls.yaml"


def schedules(path=CONFIG, *, burst=False):
    c = read_input(path)
    study = WellStudy.from_yaml(HERE / c["study"])
    for name in c["profiles"]:
        study = study.with_profile(HERE / name)
    if burst:
        study = study.with_profile(HERE / c["burst_profile"])
        c["readouts"].extend(c["burst_readouts"])
    well = Well(**c["well"])
    observation = replace(study.observation, withdrawal=None, holdouts=(), interval_min=c["interval_min"],
                          cell_readouts=(*study.observation.cell_readouts, *c["readouts"]))
    medium = c["background_nM"]
    change = c["replacement"]
    for name, (first, *later) in c["mitogen_nM"].items():
        events = tuple(Exchange(time_min=t, fraction=change["fraction"],
                                fresh_nM=dict(medium, drug=change["drug"], mitogen=amount))
                       for t, amount in zip(c["exchange_min"], later, strict=True))
        protocol = replace(study.protocol, wells=(well,), initial_nM=dict(medium, mitogen=first),
                           positions=c["positions"], exchanges=events, treatment_min=c["early_min"], end_min=c["end_min"])
        yield name, replace(study, protocol=protocol, observation=observation,
                            files={**study.files, str(path): fingerprint(path)}), c["capacity"]


def run(output, executable, backend, temporary_snapshots, path=CONFIG, *, burst=False):
    rows = []
    for label, study, capacity in schedules(path, burst=burst):
        folder = output / label
        study.run(folder, executable=executable, backend=backend, revision=fingerprint(executable),
                  capacity=capacity, diagnostic=True, temporary_snapshots=temporary_snapshots)
        for file in sorted(folder.glob("variant-*/*/seed-*/lifetimes.csv")):
            samples = records(file.parent / "cell_readouts.csv")
            for track in records(file):
                if int(track["generation"]) != 0:
                    continue
                start = track["cell_id"]
                prior = [s for s in samples if s["ID"] == start and float(s["time"]) < float(track["end_min"])]
                rows.append(dict(arm=label, well=file.parent.relative_to(folder).as_posix(), **track,
                                 min_atp_fmol=min(float(s["chemical_pool_ATP"]) for s in prior),
                                 peak_loaded_fmol=max(float(s["chemical_pool_loaded_MCM"]) for s in prior),
                                 peak_active_E_fmol=max(float(s["chemical_pool_cyclin_E_CDK2"]) for s in prior)))
    write_rows(output / "founders.csv", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--temporary-snapshots", type=Path)
    parser.add_argument("--burst", action="store_true")
    args = parser.parse_args()
    run(args.output, args.executable, args.backend, args.temporary_snapshots, args.config, burst=args.burst)
