"""Add a ninth, independent tracer to both arms of the protein renewal study."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

if __package__:
    from .protein_study import paired_study
else:
    from protein_study import paired_study

PROFILE = Path(__file__).parent / "profiles/components/ninth-field.yaml"


def renewal_with_tracer(*, active=True, profile=PROFILE, study=None):
    study = (study if study is not None else paired_study()).with_profile(profile)
    tracer = study.additional_profiles[-1]
    field, = tracer.settings["microenvironment_setup"]["substrates"]
    name = field["name"]
    if field["units"] != "mM":
        raise ValueError("Supply the tracer stock in mM")
    if not active:
        inert = replace(tracer, settings={"microenvironment_setup": tracer.settings["microenvironment_setup"]})
        study = replace(study, additional_profiles=(*study.additional_profiles[:-1], inert))
    exchanges = tuple(replace(e, fresh_nM={**e.fresh_nM, name: field["initial_condition"] * 1e6})
                      for e in study.protocol.exchanges)
    observe = study.observation
    if active:
        observe = replace(observe, cell_readouts=(*observe.cell_readouts, "intracellular_" + name,
                                                 "chemical_pool_retained_tracer"))
    return replace(study, protocol=replace(study.protocol, exchanges=exchanges, track_medium=True),
                   observation=observe, inventories={**study.inventories, name: name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--capacity", type=int, default=64)
    args = vars(parser.parse_args())
    directory = args.pop("output")
    directory.mkdir(parents=True)
    for label, sample in [("original", paired_study()), ("inert", renewal_with_tracer(active=False)),
                          ("active", renewal_with_tracer())]:
        sample.run(directory / label, diagnostic=True, **args)
