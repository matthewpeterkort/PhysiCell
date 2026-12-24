"""Exercise model assembly, interventions and evidence before starting a native process."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from physicell import Model
from physicell.composition.model import assemble
from physicell.experiments import Comparison, interaction, seed_summary
from physicell.study_profiles import Profile, compose, read_input
from physicell.well_summary import SummaryPlan

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/flat_well"
MODULES = EXAMPLE / "feedback"


def test_inline_and_split_owners_and_conflicts(tmp_path):
    parts = read_input(MODULES / "model.yaml")["profiles"]
    files = [f"{part['name']}.yaml" for part in parts]
    for filename, part in zip(files, parts, strict=True):
        (tmp_path / filename).write_text(yaml.safe_dump(part, sort_keys=False))
    model, report = assemble(MODULES / "model.yaml")
    assert model.to_yaml() == Model.from_profiles(*parts, input_root=MODULES).to_yaml()
    explicit = Model.from_profiles(parts[0], input_root=MODULES)
    network = explicit.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    expected = Path(__file__).resolve().parents[3] / "tests/fixtures/wells/experiment.yaml#feedback-reactions"
    network["reactions"] = read_input(expected)["reactions"]
    assert model.to_yaml() == explicit.to_yaml()
    assert report["locations"]["activate_A_rate"] == [
        "/cell_definitions/worker/phenotype/intracellular_chemistry/reactions/activate_A/rate"]
    info = model.inspect_chemistry(capacity=32, precision="fp32")
    assert info["profiles"]["worker"]["allocation"] == "proportional"
    assert info["estimated_pool_bytes"] == 32 * 6 * 4
    assert info["estimated_flux_bytes"] == 32 * 5 * 8
    with pytest.raises(ValueError, match=r"Duplicate profile first.*first.yaml.*profile 1.*profile 4"):
        Model.from_profiles(*files, "first.yaml", input_root=tmp_path)
    with pytest.raises(ValueError, match="cycle"):
        Model.from_profiles(dict(parts[0], requires=["first"]), *parts[1:])
    with pytest.raises(ValueError, match="does not export"):
        Model.from_profiles(parts[0], dict(parts[1], imports={"/unknown": "cell"}))
    base = Profile.read(parts[0], source="base.yaml")
    path = parts[0]["exports"][0] + "/initial_fmol"
    settings = {"cell_definitions": [{"name": "worker", "phenotype": {
        "intracellular_chemistry": {"species": [{"name": "ATP", "initial_fmol": 1}]}}}]}
    edit = replace(base, name="overlay", settings=settings, exports=(), origin="other.yaml")
    with pytest.raises(ValueError, match="ATP/initial_fmol.*base.yaml.*other.yaml"):
        next(compose([base, edit]))
    edit.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["species"][0]["initial_fmol"] = 2
    _, changed = next(compose([base, replace(edit, replaces=(path,))]))
    diff, = changed["changes"]
    assert (diff["path"], diff["before"], diff["after"]) == (path, 1, 2)
    shared = replace(base, name="same", scope="left", settings={"alpha": 1}, exports=())
    assert next(compose((shared, replace(shared, scope="right", settings={"beta": 2}))))[0] == {"alpha": 1, "beta": 2}


def test_named_perturbations_match_and_report_storage():
    source = Comparison.from_yaml(EXAMPLE / "study.yaml#entry-comparison")
    study = source.study
    requested = "chemical_rate_epithelial.first_phosphate"
    plan = replace(study.observation, flux_output="well", summary=SummaryPlan(columns=(requested,)))
    study = replace(study, observation=plan)
    suite = Comparison.factorial(study, {k: v for k, v in source.cases.items() if k != "reference"})
    rows = list(suite.preview(capacity=256, precision="fp32"))
    assert len(rows) == 8
    assert len({(r["plate"], r["seed"]) for r in rows}) == 1
    assert {r["chemistry"]["flux_snapshot_bytes_per_cell"] for r in rows} == {4}
    assert next(study.resolve()).model.settings["save"]["full_data"]["flux_columns"] == [requested]
    assert {v["path"] for v in rows[-1]["changes"]} == {"parameters/influx", "parameters/efflux", "parameters/activation"}
    with pytest.raises(ValueError, match="Unit conflict"):
        study.with_parameters({"influx": [1, "min"]}, reason="mismatched units")
    other = replace(study, compound=Profile.from_yaml(EXAMPLE / "study.yaml#palbociclib-compound"),
                    condition=Profile.from_yaml(EXAMPLE / "study.yaml#palbociclib-condition"))
    with pytest.raises(ValueError, match="activation.*palbociclib"):
        other.with_parameters(source.cases["no_activation"], reason="wrong compound")
    with pytest.raises(ValueError, match="both change"):
        Comparison.factorial(study, {"x": source.cases["closed"], "y": source.cases["closed"]})


def test_interaction_preserves_pairing_and_missing_values():
    rows = [dict(case=case, seed=seed, plate="p", replicate="rep1", time_min=120, well="exposure",
                 variant=0, path=f"variant-000/exposure/seed-{seed}", live=value)
            for seed in (7, 8, 9)
            for case, value in (("reference", 2), ("a", 2), ("b", 2), ("ab", None if seed == 9 else 5))]
    options = dict(first="a", second="b", both="ab", metric="live")
    effects = list(interaction(rows, **options))
    assert [row["interaction"] for row in effects] == [3, 3, None]
    result, = seed_summary(effects, metric="interaction")
    assert (result["median"], result["n"], result["total"], result["missing_seeds"]) == (3, 2, 3, [9])
    with pytest.raises(ValueError, match="Missing matched"):
        list(interaction(rows[:-1], **options))


@pytest.mark.parametrize("arm", ["p16", "oxidative", "chromatin", "combined"])
def test_rechallenge_switches_only_at_selected_exchange(arm):
    from physicell.experiments import StudySet

    config = EXAMPLE / "study.yaml#rechallenge"
    suffix = "-isolated" if arm in {"oxidative", "combined"} else ""
    study = StudySet.from_yaml(config).arm(f"{arm}-1680{suffix}")
    maintained, released = study.resolve()
    assert maintained.plating_sha256 == released.plating_sha256
    first, second = study.protocol.exchanges
    assert first.time_min == 240 and second.time_min == 1680
    for key, dose in released.well.doses_nM.items():
        assert dose > 0 and maintained.well.doses_nM[key] == 0
        assert first.fresh_nM[key] == 0 and second.fresh_nM[key] == "dose"
