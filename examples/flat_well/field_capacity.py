"""Add a ninth, independent tracer to both arms of the protein renewal study."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from physicell.experiments.arguments import study_parser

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
    args = vars(study_parser(__doc__, capacity=64).parse_args())
    directory = args.pop("output")
    directory.mkdir(parents=True)
    for label, sample in [("original", paired_study()), ("inert", renewal_with_tracer(active=False)),
                          ("active", renewal_with_tracer())]:
        sample.run(directory / label, diagnostic=True, **args)
