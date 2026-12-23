import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from physicell.study import ReplicateInput, WellStudy
from physicell.study_profiles import fingerprint

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "flat_well"


@pytest.mark.parametrize("drug", ["Gemcitabine", "Palbociclib"])
def test_gross_renewal_survives_study_yaml_without_merging_the_compound_twice(tmp_path, drug):
    from examples.flat_well.gross_study import gross_study

    (tmp_path / "concentrations.csv").write_text(f"{drug},0,30\n")
    target = tmp_path / "study.yaml"
    subprocess.run([sys.executable, str(EXAMPLE / "gross_study.py"), str(tmp_path), str(target),
                    "--drug", drug, "--well", "R1-T2", "--protein-renewal"], check=True)
    direct = gross_study(tmp_path, drug=drug, wells=["R1-T2"], protein_renewal=True)
    study = WellStudy.from_yaml(target)
    assert set(study.inventories) == {"drug", "amino_acids", "cdp_precursor", "adenylate_precursor"}
    assert study.protocol.initial_nM["drug"] == 0
    assert study.protocol.initial_nM["amino_acids"] > 0
    for case, expected in zip(study.resolve(), direct.resolve(), strict=True):
        assert case.model.to_yaml() == expected.model.to_yaml()
        assert case.plated_cells == 25000 and "attachment" in case.coverage["missing"]
        assert "influx" in case.coverage["resolved"]
        settings = case.model.settings
        phenotype = settings["cell_definitions"][0]["phenotype"]
        assert phenotype["protein_synthesis"]["energy_pool"] == "ATP"
        assert sum(m["substrate"] == "drug" for m in phenotype["metabolism"]["membrane"]) == 1
        dose = 30e-6 if case.well.name == "R1-T2" else 0
        assert [(r["time"], r["concentration"]) for r in settings["medium_schedule"]
                if r["substrate"] == "drug"] == [(1440, dose), (4320, dose)]
    legacy = next(gross_study(tmp_path, drug=drug).resolve())
    assert "protein_synthesis" not in legacy.model.settings["cell_definitions"][0]["phenotype"]


@pytest.mark.parametrize("target_sites", [None, 4])
def test_gross_plating_survives_export_and_resolves_for_matched_wells(tmp_path, target_sites):
    source = tmp_path / "plate-map"
    source.mkdir()
    (source / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    plating = tmp_path / "cells at plating.csv"
    plating.write_bytes((EXAMPLE / "study_cells.csv").read_bytes())
    destination = tmp_path / "exports"
    destination.mkdir()
    output = destination / "study.yaml"
    profile = tmp_path / "vehicle profile.yaml"
    profile_data = yaml.safe_load((EXAMPLE / "profiles" / "epithelial.yaml").read_text())
    profile_data["name"] = "synthetic-entry-control"
    chemistry = profile_data["settings"]["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    chemistry["replication"]["forks"]["early_firing_per_mM_min"] = 0.0064
    profile.write_text(yaml.safe_dump(profile_data))

    command = [sys.executable, str(EXAMPLE / "gross_study.py"), str(source), str(output),
               "--well", "R1-T2", "--plating-cells", str(plating), "--cell-profile", str(profile)]
    if target_sites is not None:
        command.extend(("--apoptosis-target-sites", str(target_sites)))
    subprocess.run(command, check=True)

    study = WellStudy.from_yaml(output)
    assert study.cell.name == "synthetic-entry-control"
    assert study.protocol.plated_cells == 4
    assert study.protocol.treatment_min == 1440
    assert [e.time_min for e in study.protocol.exchanges] == [1440, 4320]
    cases = list(study.resolve())
    assert {case.well.name for case in cases} == {"R1-T1", "R1-T2"}
    assert len(cases) == 4
    for case in cases:
        settings = yaml.safe_load(case.model.to_yaml())
        positions = settings["initial_conditions"]["cell_positions"]
        assert positions["enabled"] and positions["filename"] == str(plating)
        assert case.inputs[str(plating)] == fingerprint(plating)
        phenotype = settings["cell_definitions"][0]["phenotype"]
        chemistry = phenotype["intracellular_chemistry"]
        assert float(chemistry["replication"]["forks"]["early_firing_per_mM_min"]) == 0.0064
        apoptosis = chemistry["intrinsic_apoptosis"]
        if target_sites is None:
            assert apoptosis["mode"] == "observe"
            assert "target_sites" not in apoptosis
        else:
            assert apoptosis["mode"] == "last_site_cleavage"
            assert int(apoptosis["target_sites"]) == target_sites


def test_gross_replicates_keep_independent_positions_and_seed_lists(tmp_path):
    from examples.flat_well.gross_study import gross_study

    source = tmp_path / "plate-map"
    source.mkdir()
    (source / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    first = tmp_path / "replicate 1.csv"
    first.write_bytes((EXAMPLE / "study_cells.csv").read_bytes())
    second = tmp_path / "replicate 2.csv"
    second.write_text((EXAMPLE / "study_cells.csv").read_text().replace("0.10", "0.25"))
    common = tmp_path / "shared.csv"
    common.write_bytes((EXAMPLE / "study_cells.csv").read_bytes())

    study = gross_study(source, volumes=(0.8,), plating_cells=common,
                        replicate_inputs={"1": ReplicateInput(positions=str(first), seeds=(91, 92)),
                                          "2": ReplicateInput(positions=str(second), seeds=(93,))})
    cases = list(study.resolve())
    assert len(cases) == 8
    assert {case.plated_cells for case in cases} == {4}
    assert {case.seed for case in cases if case.well.replicate == "1"} == {91, 92}
    assert {case.seed for case in cases if case.well.replicate == "2"} == {93}
    assert {case.seed for case in cases if case.well.replicate == "3"} == {17}
    for replicate, positions in (("1", first), ("2", second), ("3", common)):
        rows = [case for case in cases if case.well.replicate == replicate]
        assert {case.positions for case in rows} == {str(positions)}
        assert {case.plating_sha256 for case in rows} == {fingerprint(positions)}
        for seed in {case.seed for case in rows}:
            pair = [case for case in rows if case.seed == seed]
            assert {case.well.name.rsplit("-", 1)[-1] for case in pair} == {"T1", "T2"}
            assert all(yaml.safe_load(case.model.to_yaml())["initial_conditions"]["cell_positions"]["filename"]
                       == str(positions) for case in pair)
    assert cases[0].inputs[str(first)] == fingerprint(first)
    assert cases[0].inputs[str(second)] == fingerprint(second)
    with pytest.raises(ValueError, match="Unknown replicate inputs"):
        gross_study(source, replicate_inputs={"unknown": ReplicateInput(seeds=(1,))})


def test_gross_rejects_plating_count_mismatch_and_applies_complete_medium_recipes(tmp_path):
    from examples.flat_well.gross_study import gross_study

    source = tmp_path / "plate-map"
    source.mkdir()
    (source / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    short = tmp_path / "short.csv"
    short.write_text("x,y,z,type\n1,1,0,epithelial\n2,2,0,epithelial\n3,3,0,epithelial\n")
    with pytest.raises(ValueError, match="Plated count"):
        list(gross_study(source, replicate_inputs={"1": ReplicateInput(positions=str(short))}).resolve())

    profile = tmp_path / "fuel profile.yaml"
    profile_data = yaml.safe_load((EXAMPLE / "profiles" / "epithelial.yaml").read_text())
    profile_data["settings"]["microenvironment_setup"]["substrates"].append({
        "name": "fuel", "units": "mM", "initial_condition": 0,
        "physical_parameter_set": {"diffusion_coefficient": 12000, "decay_rate": 0}})
    profile.write_text(yaml.safe_dump(profile_data))
    study = gross_study(source, volumes=(0.8,), cell_profile=profile,
        pre_dose_nM={"drug": 0, "mitogen": 20, "fuel": 1000},
        dosing_recipe={"drug": "dose", "mitogen": 40, "fuel": 1000},
        refresh_recipe={"drug": "dose", "mitogen": 15, "fuel": 250},
        dosing_fraction=0.5, refresh_fraction=1)
    control = next(case for case in study.resolve() if case.well.name == "R1-T1")
    settings = yaml.safe_load(control.model.to_yaml())
    initial = {field["name"]: float(field["initial_condition"])
               for field in settings["microenvironment_setup"]["substrates"]}
    assert initial == {"mitogen": 0.00002, "drug": 0, "fuel": 0.001}
    schedule = settings["medium_schedule"]
    assert [int(row["time"]) for row in schedule] == [1440] * 3 + [4320] * 3
    assert [float(row["fraction"]) for row in schedule] == [0.5] * 3 + [1] * 3
    assert float(next(row["concentration"] for row in schedule if row["substrate"] == "fuel")) == 0.001
    assert float(next(row["concentration"] for row in schedule if row["substrate"] == "drug")) == 0

    with pytest.raises(ValueError, match="every field"):
        list(gross_study(source, volumes=(0.8,), cell_profile=profile,
                         dosing_recipe={"drug": "dose", "mitogen": 40}).resolve())


def test_gross_cli_preserves_recipe_fingerprints_and_replicate_overrides(tmp_path):
    source = tmp_path / "plate-map"
    source.mkdir()
    (source / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    plating = tmp_path / "replicate.csv"
    plating.write_bytes((EXAMPLE / "study_cells.csv").read_bytes())
    plating_2 = tmp_path / "replicate-2.csv"
    plating_2.write_text((EXAMPLE / "study_cells.csv").read_text().replace("0.10", "0.25"))
    replicate_inputs = tmp_path / "replicate-inputs.yaml"
    replicate_inputs.write_text(yaml.safe_dump({"replicate_inputs": {
        "1": {"positions": plating.name, "seeds": [501, 502]},
        "2": {"positions": plating_2.name, "seeds": [503]}}}))
    pre_dose = tmp_path / "pre-dose.yaml"
    pre_dose.write_text("drug: 0\nmitogen: 20\n")
    dosing = tmp_path / "dosing.yaml"
    dosing.write_text("drug: dose\nmitogen: 40\n")
    refresh = tmp_path / "refresh.yaml"
    refresh.write_text("drug: dose\nmitogen: 10\n")
    observation = tmp_path / "observation.yaml"
    observation.write_text("mode: sampled_fields\nfields: [{name: F, x: [0, 80], y: [0, 80]}]\nsample_times_min: [0, 30]\n")
    destination = tmp_path / "study.yaml"
    command = [sys.executable, str(EXAMPLE / "gross_study.py"), str(source), str(destination),
               "--well", "R1-T2", "--well", "R2-T2", "--replicate-inputs", str(replicate_inputs),
               "--plating-cells", str(plating),
               "--pre-dose-recipe", str(pre_dose), "--dosing-recipe", str(dosing),
               "--refresh-recipe", str(refresh), "--observation", str(observation)]
    subprocess.run(command, check=True)
    study = WellStudy.from_yaml(destination)
    cases = list(study.resolve())
    assert study.observation.mode == "sampled_fields"
    assert study.observation.sample_times_min == (0, 30)
    assert study.files[str(observation)] == fingerprint(observation)
    assert {case.seed for case in cases} == {501, 502, 503}
    assert {case.well.name for case in cases} == {"R1-T1", "R1-T2", "R2-T1", "R2-T2"}
    assert {case.plating_sha256 for case in cases if case.well.replicate == "1"} == {fingerprint(plating)}
    assert {case.plating_sha256 for case in cases if case.well.replicate == "2"} == {fingerprint(plating_2)}
    assert all(case.plating_sha256 == fingerprint(plating if case.well.replicate == "1" else plating_2)
               for case in cases)
    assert study.files[str(replicate_inputs)] == fingerprint(replicate_inputs)
    assert study.files[str(pre_dose)] == fingerprint(pre_dose)
    assert study.files[str(dosing)] == fingerprint(dosing)
    assert study.files[str(refresh)] == fingerprint(refresh)
    assert all(float(case.model.settings["microenvironment_setup"]["substrates"][0]["initial_condition"])
               == pytest.approx(2e-05) for case in cases)


def test_licensing_and_checkpoint_can_be_configured_independently(tmp_path):
    from dataclasses import replace

    from physicell import Model, OriginLicensing

    from examples.flat_well.gross_study import gross_study

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    study = gross_study(tmp_path, wells=["R1-T2"], replication_control=True, bax_traffic=True)
    path = tmp_path / "licensed.yaml"
    path.write_text(next(study.resolve()).model.to_yaml())
    chemistry = Model.from_yaml(path).get_cell_type("epithelial").phenotype.intracellular_chemistry
    forks = chemistry.replication.forks
    assert forks.origin_licensing == OriginLicensing(free_helicase="MCM", loaded_helicase="loaded_MCM",
                                                   helicases_per_origin=2, minimum_loaded_origins=25000)
    assert {regulator.name for regulator in forks.firing_regulators} == {
        "active_CHK1", "phospho_Treslin_TopBP1",
    }
    assert forks.max_concurrent_forks == 12000
    assert chemistry.intrinsic_apoptosis.pore_counting == "whole"
    assert next(r.rate for r in chemistry.reactions if r.name == "return_BAX") == pytest.approx(0.2808)
    with pytest.raises(ValueError, match="whole count"):
        replace(forks, max_concurrent_forks=1)
    with pytest.raises(ValueError, match="checkpoint exceeds"):
        replace(forks, origin_licensing=replace(forks.origin_licensing, minimum_loaded_origins=50001))
    with pytest.raises(ValueError, match="equal helicase inventories"):
        bad = replace(forks, origin_licensing=replace(forks.origin_licensing, free_helicase="CDK2"))
        replace(chemistry, replication=replace(chemistry.replication, forks=bad))
    with pytest.raises(ValueError, match="conserved loading"):
        replace(chemistry, reactions=[replace(r, phase=1) if r.name == "load_MCM" else r
                                      for r in chemistry.reactions])


def test_custom_profiles_reach_native_yaml_and_preserve_source_tracking(tmp_path):
    from shutil import copytree

    from physicell import Model

    from examples.flat_well.gross_study import gross_study

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    profiles = copytree(EXAMPLE / "profiles", tmp_path / "my inputs")
    components = profiles / "components"
    edits = {
        "gross": (("protocol", "plated_cells"), 87),
        "renewal": (("sustained", "capacity_fmol_residues_per_min"), 0.42),
        "replication-control": (("forks", "max_concurrent_forks"), 14000),
        "bax-traffic": (("parameters", "bax_return", "values"), [0.15]),
    }
    for name, (keys, value) in edits.items():
        path = components / f"{name}.yaml"
        tree = row = yaml.safe_load(path.read_text())
        for key in keys[:-1]:
            row = row[key]
        row[keys[-1]] = value
        path.write_text(yaml.safe_dump(tree, sort_keys=False))

    study = gross_study(tmp_path, profiles_dir=profiles, replication_control=True, bax_traffic=True, wells=["R1-T2"])
    target = tmp_path / "model.yaml"
    case = next(study.resolve())
    assert case.plated_cells == 87
    target.write_text(case.model.to_yaml())
    phenotype = Model.from_yaml(target).get_cell_type("epithelial").phenotype
    assert phenotype.protein_synthesis.capacity_fmol_residues_per_min == pytest.approx(0.42)
    chemistry = phenotype.intracellular_chemistry
    assert chemistry.replication.forks.max_concurrent_forks == 14000
    assert next(r.rate for r in chemistry.reactions if r.name == "return_BAX") == pytest.approx(0.15)
    for name in edits:
        path = components / f"{name}.yaml"
        assert case.inputs[str(path.resolve())] == fingerprint(path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="input changed"):
        next(study.resolve())


def test_tile_scales_medium_and_area_and_only_reads_control_durations(tmp_path, monkeypatch):
    import csv

    from examples.flat_well import gross_tile

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,30\n")
    workbook = tmp_path / "control.xlsx"
    workbook.touch()

    def durations(path, dose):
        assert path == workbook.resolve() and dose == 0
        return [(720, 1080), (900, 1320)]

    monkeypatch.setattr(gross_tile, "measured_phases", durations)
    plating = tmp_path / "tile.csv"
    study = gross_tile.diagnostic_tile(tmp_path, plating, cells=64, seed=17, wells=["R1-T2"],
                                        control_durations=workbook, execute_sites=4)
    assert study.protocol.area_um2 == pytest.approx(1.9e8 * 64 / 25000)
    assert study.protocol.volumes_ml == pytest.approx((0.8 * 64 / 25000,))
    control, drug = study.resolve()
    assert control.plating_sha256 == drug.plating_sha256 == fingerprint(plating)
    with plating.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64 and {"0", "1"} <= {r["phase_index"] for r in rows}
    for r in rows:
        assert float(r["pool_fmol.MCM"]) + float(r["pool_fmol.loaded_MCM"]) == pytest.approx(0.0002)
        if r["phase_index"] == "1":
            assert float(r["dna_nucleotide_fmol"]) == pytest.approx(float(r["replication_fraction"]) * 6e9 * 0.41 / 602214076)


def test_multigeneration_arms_share_the_plate_and_resolve_to_typed_settings(tmp_path):
    from physicell.study_profiles import read_input

    from examples.flat_well.multigeneration import cycle_study

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10\n")
    config = EXAMPLE / "multigeneration.yaml"
    plate = tmp_path / "initial.csv"
    expected = None
    for name in read_input(config)["arms"]:
        study = cycle_study(tmp_path, config, name, plate, frozen=plate if plate.exists() else None)
        control, dose = study.resolve()
        expected = expected or control.plating_sha256
        assert control.plating_sha256 == expected == dose.plating_sha256
        phenotype = dose.model.get_cell_type("epithelial").phenotype
        chemistry = phenotype.intracellular_chemistry
        if name == "inheritance":
            assert chemistry.division_partition[0].fraction == 0.6
            assert chemistry.replication.forks.origin_licensing.limit_loading
        if name == "checkpoint":
            assert chemistry.molecular_checkpoint.phase == chemistry.replication.exit_phase
        if name in {"founder", "daughter"}:
            protein = next(p for p in phenotype.protein_synthesis.proteins if p.name == "E2F")
            assert protein.generation == int(name == "daughter")
        if name == "four_base":
            assert sum(chemistry.replication.forks.additional_nucleotides_per_bp.values()) == pytest.approx(1.59)
        if name in {"continuous", "licensing_feedback"}:
            assert chemistry.replication.forks.origin_licensing.minimum_loaded_origins == 0
        if name.startswith("p27_"):
            pools = {s.name: s for s in chemistry.species}
            assert pools["p27_A_CDK"].inventory == {"CDK2": 1, "cyclin_A": 1, "p27": 1}
        if name in {"licensing", "reset"}:
            load = next(r for r in chemistry.reactions if r.name == "load_MCM")
            assert load.regulators[0].name == "CDC6"
            cdc6 = next(p for p in phenotype.protein_synthesis.proteins if p.name == "CDC6")
            assert [r.name for r in cdc6.turnover_regulators] == ["APC_Cdh1", "cyclin_E_CDK2"]
        if name in {"capture", "coupled"}:
            reactions = {r.name: r for r in chemistry.reactions}
            assert reactions["capture_inserted_BAX"].reactants == {"BCL2": 1, "inserted_BAX": 1}
            assert reactions["release_inserted_BAX"].products == reactions["capture_inserted_BAX"].reactants
        if name in {"insertion", "capture", "coupled"}:
            reactions = {r.name: r for r in chemistry.reactions}
            assert reactions["pair_BAX"].reactants == {"inserted_BAX": 2}
            assert reactions["unpair_BAX"].products == {"inserted_BAX": 2}
            assert reactions["return_BAX"].reactants == {"mitochondrial_BAX": 1}
        if name == "shared_feedback":
            sources = {"supply_dADP", "supply_dTDP", "supply_dGDP", "reduction"}
            feedback = [r for r in chemistry.reactions if r.name in sources]
            assert len(feedback) == 4
            assert all(r.inhibitor == "dATP" and r.regulators[0].name == "RNR" for r in feedback)
        if name in {"washout", "disposal"}:
            drug = [event for event in dose.model.settings["medium_schedule"] if event["substrate"] == "drug"]
            assert drug[0]["concentration"] > 0 and drug[-1]["concentration"] == 0
        assert study.observation.transition_readouts


def test_summary_keeps_first_positive_separate_from_crossings_and_native_events(tmp_path):
    from examples.flat_well.multigeneration import compare_lifetimes, fate_by_generation, generations

    (tmp_path / "lifetimes.csv").write_text(
        "cell_id,generation,start_min,end_min,founder,left_censored,outcome,s_entry_min,synthesis_min,"
        "s_exit_min,division_min,death_min,commitment_min,disposal_min\n"
        "1,1,0,20,1,False,division,3,4,15,20,\n"
        "1,2,20,60,1,False,right_censored,22,23,,,\n"
        "2,1,0,45,1,False,death,9,11,,,45\n")
    (tmp_path / "first_daughters.csv").write_text("cell_id,generation,age_min\n1,1,60\n2,1,60\n")
    (tmp_path / "channels.csv").write_text(
        "cell_id,time_min,ratio\n1,1,0.5\n2,1,2\n2,8,0.8\n1,20,0.8\n")
    (tmp_path / "reconciliation.csv").write_text("live,death_onset\n1,1\n")
    reporter = dict(threshold=1, threshold_bins=dict(below="sg2", at_or_above="g1"))
    result = compare_lifetimes(tmp_path, early_age_min=10, reporter=reporter)
    assert result["daughters"] == result["imaged"] == 2
    assert result["first_positive"] == result["crossed"] == 1
    assert result["synthesis_by_age"] == 2
    assert result["copied"] == result["division"] == result["death"] == 1
    rescored = compare_lifetimes(tmp_path, early_age_min=10, reporter=dict(reporter, threshold=0.4))
    assert rescored["first_positive"] == rescored["crossed"] == 0
    assert rescored["copied"] == rescored["division"] == 1
    selected, other = fate_by_generation(tmp_path)
    assert selected["deaths_by_followup_age"] == 1 and other["deaths_by_followup_age"] is None
    assert result["selected_deaths_at_end"] == 1 and result["other_deaths_at_end"] == 0
    first, second = generations(tmp_path)
    assert first["lifetimes"] == 2 and second["lifetimes"] == second["still_in_s"] == 1


def test_density_and_depth_do_not_change_the_same_control(tmp_path):
    from examples.flat_well.gross_tile import diagnostic_tile

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,10\n")
    plates = [diagnostic_tile(tmp_path, tmp_path / f"plate-{factor}.csv", cells=16, seed=1, wells=["R1-T2"],
                              volume_ml=0.8, plated_density_factor=factor).protocol for factor in (1, 2)]
    assert plates[0].area_um2 == 2 * plates[1].area_um2
    assert plates[0].volumes_ml[0] == 2 * plates[1].volumes_ml[0]
    assert plates[0].plated_cells == plates[1].plated_cells
    with pytest.raises(ValueError, match="count"):
        diagnostic_tile(tmp_path, None, cells=4, seed=1, wells=["R1-T2"], frozen_plate=plates[0].positions)


def test_match_before_mitogen_restore_keeps_censored_and_rejects_different_histories(tmp_path):
    from examples.flat_well.multigeneration import matched_g1

    left, right = tmp_path / "left", tmp_path / "right"
    for folder in (left, right):
        folder.mkdir()
        (folder / "cell_readouts.csv").write_text("ID,time,current_phase,ATP\n5,10,4,0.02\n")
        end = "30,division,11,24,30," if folder == right else "40,right_censored,15,,,"
        (folder / "lifetimes.csv").write_text(
            "cell_id,generation,start_min,founder,parent_id,parent_generation,end_min,outcome,"
            "synthesis_min,s_exit_min,division_min,death_min\n5,1,8,5,5,0," + end + "\n")
    pair, = matched_g1(left, right, at_min=10, g1_code=4)
    assert pair["control_synthesis_min"] == 5 and pair["control_s_exit_min"] is None
    assert pair["intervention_s_exit_min"] == 14 and pair["intervention_division_min"] == 20
    (right / "cell_readouts.csv").write_text("ID,time,current_phase,ATP\n5,10,4,0.01\n")
    with pytest.raises(ValueError, match="readouts"):
        list(matched_g1(left, right, at_min=10, g1_code=4))


def test_reporter_can_turn_positive_before_first_incorporation(tmp_path):
    from examples.flat_well.multigeneration import compare_lifetimes

    (tmp_path / "lifetimes.csv").write_text(
        "cell_id,generation,start_min,end_min,s_entry_min,synthesis_min\n1,1,30,90,47,48\n2,1,30,90,35,37\n")
    (tmp_path / "first_daughters.csv").write_text("cell_id,generation,age_min\n1,1,20\n2,1,20\n")
    (tmp_path / "channels.csv").write_text("cell_id,time_min,ratio\n1,45,0.5\n2,45,0.5\n")
    (tmp_path / "reconciliation.csv").write_text("live,death_onset\n2,0\n")
    reporter = dict(threshold=1, threshold_bins=dict(below="sg2", at_or_above="g1"))
    result = compare_lifetimes(tmp_path, early_age_min=10, reporter=reporter, interval_min=10)
    assert result["reporter_sg2_at_age"] == result["synthesis_by_age"] == 2
    assert result["reporter_sg2_before_synthesis"] == 1


@pytest.mark.parametrize("drug,program,condition", [
    ("Gemcitabine", "response", "medium"),
    ("Gemcitabine", "transfer", "pulse"),
    ("Palbociclib", "alternate", "medium"),
])
def test_culture_input_survives_relocation_with_identical_dosing_and_founders(tmp_path, drug, program, condition):
    from examples.flat_well.culture_study import build, write_native

    (tmp_path / "concentrations.csv").write_text(f"{drug},0,10\n")
    root = tmp_path / "frozen"
    study, capacity = build(tmp_path, root, size="pilot", replicate="1", wells=["R1-T2"], drug=drug,
                            program=program, condition=condition)
    control, exposed = study.resolve()
    assert control.plated_cells == exposed.plated_cells == 64 < capacity
    assert control.plating_sha256 == exposed.plating_sha256 == fingerprint(root / "plate.csv")
    assert control.seed == exposed.seed
    assert len(study.observation.fields) == 4
    assert study.observation.summary.thresholds == (0.8,)
    write_native(exposed, root / "direct.yaml")
    moved = root.rename(tmp_path / "moved")
    replay = WellStudy.from_yaml(moved / "study.yaml")
    _, replayed = replay.resolve()
    emitted = yaml.safe_load((moved / "direct.yaml").read_text())
    absolute = yaml.safe_load(replayed.model.to_yaml())
    positions = emitted["initial_conditions"]["cell_positions"]
    positions["filename"] = str(moved / positions["filename"])
    assert emitted == absolute
    fluid = emitted["well_fluid"]
    assert int(fluid["layers"]) == 8 and "chemistry" not in fluid
    assert [float(x["fresh_mM"]["drug"]) for x in fluid["events"]] == [1e-5, 0 if condition == "pulse" else 1e-5]
    stocks = {s["name"]: s for s in emitted["microenvironment_setup"]["substrates"]}
    assert float(stocks["oxygen"]["initial_condition"]) == 0.2
    assert float(stocks["glucose"]["physical_parameter_set"]["diffusion_coefficient"]) == 36960
    (moved / "plate.csv").write_text("changed")
    with pytest.raises(ValueError, match="fingerprint|hash|input|changed"):
        list(replay.resolve())


def test_culture_rejects_unmatched_condition_and_mesh(tmp_path):
    from examples.flat_well.culture_study import build

    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,10\n")
    options = dict(size="pilot", replicate="1", wells=["R1-T2"], drug="Gemcitabine", program="response")
    for changes, error in (({"typo": 1}, "Unknown"), ({"omit": ["absent"]}, "inactive"),
                           ({"mesh_multiplier": 3}, "mesh multiplier")):
        with pytest.raises(ValueError, match=error):
            build(tmp_path, tmp_path / "invalid", override=changes, **options)
