"""Protein supply controls shared by native and Python regressions."""

from dataclasses import replace

from physicell.study import WellStudy
from physicell.study_profiles import Profile
from resident_cases import ROOT
from well_cases import experiment_path

PROFILES = ROOT / "examples/flat_well/profiles"


def paired_study(compound="gemcitabine"):
    study = WellStudy.from_yaml(PROFILES / "renewal/experiment.yaml#paired")
    if compound == "gemcitabine":
        return study
    obs = study.observation
    return replace(study, compound=Profile.from_yaml(PROFILES.parent / f"study.yaml#{compound}-compound"),
                   condition=Profile.from_yaml(PROFILES.parent / f"study.yaml#{compound}-condition"),
                   observation=replace(obs, cell_readouts=tuple(k for k in obs.cell_readouts
                                                               if not k.startswith("chemical_pool_dFd"))))


def renewal_with_tracer(*, active=True, profile=None, study=None):
    study = (study or paired_study()).with_profile(profile or experiment_path("ninth-field"))
    tracer = study.additional_profiles[-1]
    field, = tracer.settings["microenvironment_setup"]["substrates"]
    name = field["name"]
    assert field["units"] == "mM"
    if not active:
        tracer = replace(tracer, settings={"microenvironment_setup": tracer.settings["microenvironment_setup"]})
        study = replace(study, additional_profiles=(*study.additional_profiles[:-1], tracer))
    exchanges = tuple(replace(e, fresh_nM={**e.fresh_nM, name: field["initial_condition"] * 1e6})
                      for e in study.protocol.exchanges)
    return replace(study, protocol=replace(study.protocol, exchanges=exchanges, track_medium=True),
                   inventories={**study.inventories, name: name})
