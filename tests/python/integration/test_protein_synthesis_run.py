"""Exercise generated reactions, finite supply and the two native update clocks."""

import csv
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from physicell import (
    ExpressionCapacity,
    Model,
    ProteinProduction,
    ProteinSynthesis,
    Snapshot,
    TranslationActivity,
)
from physicell.study_profiles import read_input
from resident_cases import ROOT, launch, write_model

pytestmark = pytest.mark.gpu
CLI = ROOT / "project_gpu"
# A 2,400-step trajectory takes over two minutes under CPU emulation.
LONG_RUN_TIMEOUT = 900 if os.environ.get("PHYSICELL_SYCL_DEVICE") == "cpu" else 120


def _model():
    data = yaml.safe_load((ROOT / "tests/fixtures/wells/native/mechanistic.yaml").read_text())
    data["overall"].update(dt_diffusion=1, dt_mechanics=1, dt_phenotype=1, max_time=0.5)
    data["save"]["full_data"]["interval"] = 1
    del data["medium_schedule"]
    p = data["cell_definitions"][0]["phenotype"]
    del p["metabolism"]
    p["cycle"]["initial_phase"] = 0
    p["volume"] = dict(total=1000, nuclear=200, fluid_fraction=0.5)
    p["intracellular_chemistry"] = dict(record_fluxes=True, species=[
        dict(name="aa", initial_fmol=4), dict(name="ATP", initial_fmol=6, inventory={"adenosine": 1}),
        dict(name="ADP", inventory={"adenosine": 1}), dict(name="P"), dict(name="Q")
    ], reactions=[dict(name="other", rate=4, reactants={"ATP": 1}, products={"ADP": 1})])
    p["protein_synthesis"] = dict(
        reference_volume_um3=1000, size_basis="total", capacity_fmol_residues_per_min=4,
        amino_acid_pool="aa", energy_pool="ATP", spent_energy_pool="ADP", proteins=[
            dict(name="P", synthesis_fmol_per_min=2, residues_per_protein=2, energy_per_protein=4),
            dict(name="Q", synthesis_fmol_per_min=1, residues_per_protein=4, energy_per_protein=8),
        ])
    return data, p, p["intracellular_chemistry"], p["protein_synthesis"]


def _run(data, folder: Path, *args, timeout=120):
    path = folder.with_suffix(".yaml")
    write_model(data, path)
    result = launch(CLI, path, "--run-dir", folder, "--snapshots", "on", "--snapshot-format", "compact",
                    "--capacity", "8", *args, timeout=timeout)
    assert result.returncode == 0, result.stderr + result.stdout
    return [Snapshot(f) for f in sorted(folder.glob("output*.json"))]


def _values(frame, *names):
    return [frame.cell_column("chemical_pool_" + name).item() for name in names]


def test_shared_translation_and_ordinary_atp_use(tmp_path):
    data, _, chemistry, production = _model()
    for label, residues, capacity, expected in (
        ("shared", 4, 4, (0.5, 0.25, 2, 0, 6, 2)),
        ("empty", 0, 4, (0, 0, 0, 2, 4, 4)),
        ("off", 4, 0, (0, 0, 4, 2, 4, 4)),
    ):
        chemistry["species"][0]["initial_fmol"] = residues
        production["capacity_fmol_residues_per_min"] = capacity
        for order in (0, 1):
            frame = _run(data, tmp_path / f"{label}-{order}")[-1]
            actual = _values(frame, "P", "Q", "aa", "ATP", "ADP")
            actual.append(frame.cell_column("chemical_extent_cancer.other").item())
            assert actual == pytest.approx(expected, abs=1e-5)
            production["proteins"].reverse()


def test_counted_production_allocates_whole_events_and_keeps_disabled_flux_continuous(tmp_path):
    data, _, chemistry, production = _model()
    production["capacity_fmol_residues_per_min"] = 1 / 602214076
    production["proteins"] = [
        dict(name=name, synthesis_fmol_per_min=100 / 602214076, residues_per_protein=1,
             energy_per_protein=1, counting={"initial_molecules": 0})
        for name in ("P", "Q")
    ]
    counted = _run(deepcopy(data), tmp_path / "counted")[-1]
    p_count, q_count = (counted.cell_column("chemical_pool_" + name).item() * 602214076 for name in ("P", "Q"))
    p_flux, q_flux = (counted.cell_column("chemical_extent_cancer.synthesize_" + name).item() * 602214076
                      for name in ("P", "Q"))
    assert p_count + q_count == pytest.approx(1, abs=2e-4)
    assert p_flux + q_flux == pytest.approx(1, abs=2e-4)
    assert sorted(round(value) for value in (p_count, q_count)) == [0, 1]

    production["proteins"].reverse()
    reordered = _run(deepcopy(data), tmp_path / "reordered")[-1]
    same_winner = [name for name in ("P", "Q")
                   if counted.cell_column("chemical_pool_" + name).item() > 0]
    assert [name for name in ("P", "Q") if reordered.cell_column("chemical_pool_" + name).item() > 0] == same_winner

    disabled_data = deepcopy(data)
    for protein in disabled_data["cell_definitions"][0]["phenotype"]["protein_synthesis"]["proteins"]:
        protein.pop("counting")
    continuous = _run(disabled_data, tmp_path / "continuous")[-1]
    continuous_counts = [continuous.cell_column("chemical_pool_" + name).item() * 602214076 for name in ("P", "Q")]
    assert sum(continuous_counts) == pytest.approx(1, abs=2e-4)
    assert any(abs(value - round(value)) > 0.1 for value in continuous_counts)

    invalid_data = deepcopy(data)
    invalid_data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["substeps"] = 2
    invalid_path = tmp_path / "invalid-counted.yaml"
    write_model(invalid_data, invalid_path)
    invalid = launch(CLI, invalid_path, "--run-dir", tmp_path / "invalid-counted-run",
                     "--snapshots", "off", "--capacity", "8", timeout=120)
    assert invalid.returncode != 0


@pytest.mark.parametrize("species,reactions", [(48, 47), (48, 48), (48, 49), (64, 64), (64, 65), (48, 112), (49, 112)])
def test_last_reaction_consumes_last_pool_across_workspace_boundary(tmp_path, species, reactions):
    data, p, chemistry, _ = _model()
    del p["protein_synthesis"]
    chemistry["species"] = [dict(name=f"x{i}", initial_fmol=1) for i in range(species)]
    chemistry["reactions"] = [
        dict(name=f"r{i}", rate=0, reactants={"x0": 1}, products={"x1": 1}) for i in range(reactions - 1)
    ] + [dict(name="last", rate=0.25, reactants={f"x{species-1}": 1}, products={"x0": 1})]
    frame = _run(data, tmp_path / "out")[-1]
    assert _values(frame, f"x{species-1}", "x0") == pytest.approx([0.75, 1.25])
    assert frame.cell_column("chemical_extent_cancer.last").item() == pytest.approx(0.25)


def test_maturation_partial_recovery_and_selective_bound_turnover(tmp_path):
    data, _, ch, synthesis = _model()
    ch["species"][3].update(initial_fmol=2, inventory={"P": 1})
    ch["species"].extend([dict(name="new_P", initial_fmol=2, inventory={"P": 1}),
                          dict(name="partner", inventory={"partner": 1}),
                          dict(name="bound", initial_fmol=1, inventory={"partner": 1, "P": 1})])
    ch["reactions"] = [dict(name="selective", law="first_order", driver="bound", rate=1,
                            reactants={"bound": 1}, products={"partner": 1})]
    synthesis["proteins"] = [dict(name="P", synthesis_fmol_per_min=0, residues_per_protein=2,
                                  energy_per_protein=4, half_life_min=1, recycling_fraction=0.75,
                                  immature_pool="new_P", maturation_per_min=0.6931471805599453,
                                  degradation_reactions=["selective"])]
    frame = _run(data, tmp_path / "release")[-1]
    assert _values(frame, "new_P", "P", "partner", "bound", "aa", "ATP") == pytest.approx([1, 2, 1, 0, 7, 6])
    assert frame.cell_column("chemical_extent_cancer.degrade_P").item() == pytest.approx(1)
    assert frame.cell_column("chemical_extent_cancer.mature_P").item() == pytest.approx(1)


def test_rb_replenishment_uses_translation_budget_during_s(tmp_path):
    profile = ROOT / "examples/flat_well/profiles/pilot/experiment.yaml#rb-renewal"
    overlay = read_input(profile)["settings"]["cell_definitions"][0]["phenotype"]
    data, phenotype, chemistry, program = _model()
    chemistry["species"].extend([
        {"name": "Rb", "inventory": {"Rb": 1}},
        {"name": "phospho_Rb", "inventory": {"Rb": 1}},
        {"name": "E2F", "inventory": {"E2F": 1}},
        {"name": "Rb_E2F", "inventory": {"Rb": 1, "E2F": 1}, "initial_fmol": 1},
    ])
    chemistry["reactions"] = overlay["intracellular_chemistry"]["reactions"]
    program["proteins"] = overlay["protein_synthesis"]["proteins"]
    target = program["proteins"][0]
    for phase, label in ((0, "g1"), (1, "s")):
        phenotype["cycle"]["initial_phase"] = phase
        frame = _run(data, tmp_path / label)[-1]
        free, bound, e2f, spent = _values(frame, "Rb", "Rb_E2F", "E2F", "ADP")
        translated = frame.cell_column("chemical_extent_cancer.synthesize_Rb").item()
        assert bound + e2f == pytest.approx(1, abs=1e-6)
        assert e2f > 0
        if phase == 0:
            assert free == translated == spent == 0
        else:
            assert translated > 0 and free > 0
            assert spent == pytest.approx(translated * target["energy_per_protein"], rel=1e-5)


def test_cdk_maintains_rb_phosphorylation_during_s(tmp_path):
    profile = ROOT / "tests/fixtures/wells/mechanisms.yaml#rb-s-phase-feedback"
    overlay = read_input(profile)["settings"]["cell_definitions"][0]["phenotype"]
    data, phenotype, chemistry, _ = _model()
    del phenotype["protein_synthesis"]
    chemistry["species"] = [
        {"name": "phospho_Rb", "inventory": {"Rb": 1}},
        {"name": "E2F", "inventory": {"E2F": 1}},
        {"name": "Rb_E2F", "inventory": {"Rb": 1, "E2F": 1}, "initial_fmol": 1},
        {"name": "cyclin_E_CDK2"},
        {"name": "cyclin_A_CDK"},
    ]
    chemistry["reactions"] = overlay["intracellular_chemistry"]["reactions"]
    for label, phase, cdk in (("g1", 0, 1), ("s-inhibited", 1, 0), ("s-active", 1, 1)):
        phenotype["cycle"]["initial_phase"] = phase
        chemistry["species"][-1]["initial_fmol"] = cdk
        frame = _run(data, tmp_path / label)[-1]
        phosphorylated, bound, e2f = _values(frame, "phospho_Rb", "Rb_E2F", "E2F")
        assert phosphorylated + bound == pytest.approx(1, abs=1e-6)
        assert e2f == pytest.approx(phosphorylated, abs=1e-6)
        if label == "s-active":
            assert phosphorylated > 0
        else:
            assert phosphorylated == 0


def _coupled(recovery):
    data, p, ch, synthesis = _model()
    data["overall"].update(dt_phenotype=3, max_time=4.5)
    fields = data["microenvironment_setup"]["substrates"]
    for name in ("oxygen", "glucose", "lactate"):
        fields.append(dict(fields[0], name=name))
    data["medium_schedule"] = [dict(time=2, substrate="oxygen", fraction=1, concentration=1)]
    atp = dict(energy_pool="ATP", spent_energy_pool="ADP", reference_volume_um3=500, size_basis="solid",
               maintenance_fmol_per_min=1, max_recharges_per_carrier_per_min=5)
    p["metabolism"] = dict(
        uptake=[dict(substrate=name, max_rate=10, half_saturation=0.01) for name in ("oxygen", "glucose")],
        glycolysis=dict(glucose="glucose", lactate="lactate", lactate_per_glucose=1),
        atp=dict(oxygen="oxygen", lactate="lactate", p_to_o2=1, leak_weight=0, atp_linked_fraction=1,
                 leak_fraction=0, glycolytic_atp_per_lactate=1, coupling=atp))
    ch["species"][0]["initial_fmol"] = 80
    ch["species"][1]["initial_fmol"] = 0
    ch["species"][2]["initial_fmol"] = 10
    ch["reactions"] = []
    synthesis.update(reference_volume_um3=500, size_basis="solid", proteins=synthesis["proteins"][:1],
                     solid_growth=dict(proteins=["P"], solid_um3_per_fmol_residue=2, nuclear_fraction=0.25))
    if recovery:
        atp["maintenance_memory_min"] = 2
        synthesis["capacity_regulators"] = [
            dict(source="maintenance_shortfall", units="none", half=0.25, hill=1, effect="inhibit")]
    return data


def test_refeeding_changes_production_and_pending_growth_survives_restart(tmp_path):
    control = _run(_coupled(False), tmp_path / "control")
    data = _coupled(True)
    path = tmp_path / "growth.pc"
    frames = _run(data, tmp_path / "recovery", "--checkpoint", path, "--checkpoint-interval", "3")
    starved, refed = frames[1:3]
    assert _values(starved, "P", "ATP", "ADP") == pytest.approx([0, 0, 10])
    assert starved.cell_column("maintenance_shortfall_history").item() == pytest.approx(1 - np.exp(-1))
    assert starved.cell_column("chemical_extent_cancer.maintenance_unmet").item() == pytest.approx(2)
    assert 0 < _values(refed, "P")[0] < _values(control[2], "P")[0]
    assert refed.cell_column("pending_protein_solid").item() == pytest.approx(4 * _values(refed, "P")[0])
    assert refed.substrate("oxygen").item() < 1
    for f in frames:
        made, aa, atp, adp = _values(f, "P", "aa", "ATP", "ADP")
        assert aa + 2 * made == pytest.approx(80)
        assert atp + adp == pytest.approx(10)
        paid, charged = (f.cell_column("chemical_extent_cancer." + name).item()
                         for name in ("maintenance_paid", "atp_recharged"))
        assert charged == pytest.approx(paid + atp + 4 * made, abs=1e-5)
    assert frames[3].cell_column("pending_protein_solid").item() == 0
    assert frames[3].cell_column("total_volume").item() > refed.cell_column("total_volume").item()
    replay = _run(data, tmp_path / "resumed", "--resume", path)
    assert replay
    for f in replay:
        expected = Snapshot(tmp_path / "recovery" / f.path.name)
        for column in ("chemical_pool_P", "maintenance_shortfall_history", "total_volume", "pending_protein_solid"):
            np.testing.assert_array_equal(f.cell_column(column), expected.cell_column(column))


def test_two_cells_cannot_translate_more_than_the_field_supplies(tmp_path):
    data, p, ch, production = _model()
    positions = tmp_path / "two.csv"
    positions.write_text("x,y,z,type\n-8,0,0,cancer\n8,0,0,cancer\n")
    data["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
    data["microenvironment_setup"]["substrates"][0]["initial_condition"] = 0.01
    ch["species"][0] = dict(name="aa", substrate="compound")
    ch["reactions"] = []
    production["proteins"] = production["proteins"][:1]
    membrane = dict(substrate="compound", kin=20, kout=0, transport_only=True)
    p["metabolism"] = dict(uptake=[], membrane=[membrane])
    for mode, influx in (("pulse", 20), ("closed", 0)):
        membrane["kin"] = influx
        frame = _run(data, tmp_path / mode)[-1]
        ledger = frame.well_material_fmol()
        free = ledger["intracellular"]["membrane_compound"]
        incorporated = 2 * frame.cell_column("chemical_pool_P").sum()
        assert ledger["field"]["compound"] + free + incorporated == pytest.approx(0.64, abs=2e-6)
        if influx:
            assert 0 < incorporated <= 0.64
        else:
            assert incorporated == 0


@pytest.mark.parametrize("compound", ["gemcitabine", "palbociclib"])
def test_full_well_keeps_both_precursor_routes_and_protein_costs_visible(tmp_path, compound):
    from dataclasses import replace

    from renewal_fixtures import paired_study

    study = paired_study(compound)
    observation = replace(study.observation, mode="sampled_fields", sample_times_min=(0, 5, 12, 50, 110, 230))
    study = replace(study, observation=observation)
    output = study.run(tmp_path / compound, executable=CLI, backend="integration", revision="synthetic",
                       diagnostic=True, capacity=64)
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["field"] for row in rows} == {"well", "central", "sampled"}
    assert all(row["available"] == "False" for row in rows if float(row["minutes_since_dosing"]) == 12)
    for case in study.resolve():
        folder = output.parent / case.key
        with (folder / "protein_material.csv").open() as stream:
            audit = list(csv.DictReader(stream))
        end = audit[-1]
        assert float(end["atp_recharged_fmol"]) > 0
        assert float(end["residues_recovered_fmol"]) > 0
        assert float(end["residues_lost_fmol"]) > 0
        with (folder / "bath.csv").open() as stream:
            balances = list(csv.DictReader(stream))
        assert {row["substrate"] for row in balances} == set(study.inventories)
        for row in balances:
            scale = float(row["initial_fmol"]) + float(row["added_fmol"])
            assert abs(float(row["residual_fmol"])) < 5e-5 * max(1, scale), row
        frame = Snapshot(folder / "native" / "final.json")
        for reaction in ("synthesize_bulk_protein", "CDP_precursor_conversion", "adenylate_release"):
            assert frame.cell_column("chemical_extent_epithelial." + reaction).sum() > 0


def test_renewal_supports_daughter_replication_and_restart(tmp_path):
    from physicell.study import WellStudy

    def read(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))

    checkpoint_min = 2750
    for supplied in (False, True):
        study = WellStudy.from_yaml(ROOT / "examples/flat_well/profiles/renewal/experiment.yaml#generation")
        if not supplied:
            phenotype = study.additional_profiles[-1].settings["cell_definitions"][0]["phenotype"]
            next(r for r in phenotype["metabolism"]["membrane"] if r["substrate"] == "cdp_precursor")["kin"] = 0
        root = tmp_path / ("fed" if supplied else "depleted")
        study.run(root, executable=CLI, backend="integration", revision="synthetic", diagnostic=True,
                  capacity=64, checkpoint_interval=checkpoint_min if supplied else None)
        folder = root / next(study.resolve()).key
        lives = read(folder / "lifetimes.csv")
        for row in read(folder / "bath.csv"):
            scale = max(1, float(row["initial_fmol"]) + float(row["added_fmol"]))
            assert abs(float(row["residual_fmol"])) < 5e-5 * scale
        final = Snapshot(folder / "native" / "final.json")
        conversion = final.cell_column("chemical_extent_epithelial.CDP_precursor_conversion").sum()
        if not supplied:
            assert conversion == 0 and len(lives) == 1
            assert lives[0]["synthesis_min"] and not lives[0]["s_exit_min"]
            assert final.cell_column("dna_nucleotide").sum() <= 0.1001
            continue
        assert conversion > 12
        founders = [row for row in lives if row["generation"] == "0"]
        daughters = [row for row in lives if row["generation"] == "1"]
        assert len(founders) == 1 and {int(row["cell_id"]) for row in daughters} == {0, 1}
        for row in founders + daughters:
            times = [float(row[key]) for key in ("origin_min", "s_entry_min", "synthesis_min",
                                                 "s_exit_min", "division_min")]
            assert times == sorted(times)
        assert all(row["parent_id"] == founders[0]["cell_id"] and
                   row["start_min"] == founders[0]["division_min"] for row in daughters)
        assert all(float(row["synthesis_min"]) < checkpoint_min < float(row["s_exit_min"])
                   for row in daughters)

        replay = tmp_path / "replay"
        result = launch(CLI, folder / "model.yaml", "--run-dir", replay, "--snapshots", "on",
                        "--snapshot-format", "compact", "--capacity", "64",
                        "--resume", folder / "native" / "latest.pc", timeout=LONG_RUN_TIMEOUT)
        assert result.returncode == 0, result.stderr
        restored = Snapshot(replay / "final.json")
        for column in ("ID", "chemical_pool_CDC7", "chemical_pool_ATP", "chemical_pool_dCTP", "dna_nucleotide",
                       "chemical_extent_epithelial.synthesize_RNR", "total_volume", "maintenance_shortfall_history"):
            np.testing.assert_array_equal(restored.cell_column(column), final.cell_column(column))


def test_regulated_synthesis_requires_residues_and_mature_cdc7(tmp_path):
    from physicell.study import WellStudy

    for label in ("fed", "depleted", "trapped", "off"):
        study = WellStudy.from_yaml(ROOT / "examples/flat_well/profiles/renewal/experiment.yaml#generation")
        data = yaml.safe_load(next(study.resolve()).model.to_yaml())
        data["overall"]["max_time"] = 59.5
        data["save"]["full_data"]["interval"] = 5
        del data["medium_schedule"]
        program = data["cell_definitions"][0]["phenotype"]["protein_synthesis"]
        chemistry = data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        forks = chemistry["replication"]["forks"]
        del forks["late_kinase"], forks["late_firing_per_mM_min"]
        losses = {r for t in program["proteins"] for r in t.get("degradation_reactions", ())}
        chemistry["reactions"] = [r for r in chemistry["reactions"] if r["name"] not in losses]
        for target in program["proteins"]:
            for key in ("half_life_min", "turnover_regulators", "degradation_reactions", "recycling_fraction"):
                target.pop(key, None)
            if "immature_pool" in target:
                target["maturation_per_min"] = 0 if label == "trapped" else 0.2
        if label == "depleted":
            fields = data["microenvironment_setup"]["substrates"]
            next(f for f in fields if f["name"] == "amino_acids")["initial_condition"] = 0
        elif label == "off":
            next(p for p in program["proteins"] if p["name"] == "CDC7")["synthesis_fmol_per_min"] = 0
        frames = _run(data, tmp_path / label)
        final = frames[-1]
        for name in ("cyclin_D_CDK46", "cyclin_A", "EMI1", "p21", "BH3", "bulk_protein"):
            made = final.cell_column("chemical_extent_epithelial.synthesize_" + name).item()
            assert (made > 0) == (label != "depleted")
        immature, mature = _values(final, "CDC7_immature", "CDC7")
        if label == "fed":
            assert mature > 0 and final.cell_column("synthesis_onset_time").item() > 0
        else:
            assert (immature > 0) == (label == "trapped")
            assert mature == 0 and final.cell_column("mcm_phosphorylated_fraction").item() == 0
            assert final.cell_column("origin_firing_time").item() < 0


def test_only_mature_kinase_can_initiate_replication(tmp_path):
    data, _, ch, program = _model()
    data["overall"]["max_time"] = 3.5
    ch["species"] += [dict(name="immature", inventory={"P": 1}),
                      dict(name="early", initial_fmol=1), dict(name="natural", initial_fmol=2)]
    ch["species"][3]["inventory"] = {"P": 1}
    ch["reactions"] = []
    ch["replication"] = dict(phase=1, exit_phase=2, nucleotide="natural", forks=dict(
        entry_phase=0, licensed_origins=100, initial_fired_origins=0, template_bp=1e6, nucleotides_per_bp=1,
        speed_bp_per_min=100, licensing_kinase="P", early_kinase="early", phosphorylation_per_mM_min=10,
        dephosphorylation_per_min=0, initial_phosphorylated=0, early_firing_per_mM_min=100,
        stall_per_min=0, restart_per_min=0))
    program["proteins"] = program["proteins"][:1]
    for label, production, maturation in (("on", 1, 1), ("trapped", 1, 0), ("off", 0, 1)):
        program["proteins"][0].update(immature_pool="immature", maturation_per_min=maturation,
                                      synthesis_fmol_per_min=production)
        frames = _run(data, tmp_path / label)
        assert _values(frames[0], "immature", "P") == pytest.approx([production, 0])
        assert frames[1].cell_column("mcm_phosphorylated_fraction").item() == 0
        if label == "on":
            assert _values(frames[1], "P")[0] > 0
            assert frames[2].cell_column("mcm_phosphorylated_fraction").item() > 0
            assert frames[-1].cell_column("synthesis_onset_time").item() > 0
        else:
            assert frames[-1].cell_column("origin_firing_time").item() < 0
            assert frames[-1].cell_column("dna_nucleotide").item() == 0


def test_division_partitions_protein_and_total_capacity(tmp_path):
    data, p, ch, program = _model()
    data["overall"]["max_time"] = 2.5
    p["cycle"]["initial_phase"] = 3
    p["cycle"]["phase_durations"][-1]["value"] = 1
    ch["species"][3]["initial_fmol"] = 2
    ch["species"][1]["initial_fmol"] = 30
    ch["species"][0]["initial_fmol"] = 30
    ch["reactions"] = []
    program["proteins"] = program["proteins"][:1]
    program.update(size_basis="solid", reference_volume_um3=500, solid_growth=dict(
        proteins=["P"],
        solid_um3_per_fmol_residue=1, nuclear_fraction=0.2))
    frames = _run(data, tmp_path / "division")
    daughters = next(frame for frame in frames if frame.cell_count == 2)
    assert sorted(daughters.cell_column("ID").tolist()) == [0, 1]
    for frame in frames:
        def total(column):
            return float(frame.cell_column(column).sum())

        made = total("chemical_extent_cancer.synthesize_P")
        assert total("chemical_pool_P") == pytest.approx(2 + made)
        assert total("chemical_pool_aa") == pytest.approx(30 - 2 * made)
        assert total("chemical_pool_ATP") + total("chemical_pool_ADP") == pytest.approx(30)
    assert frames[-1].cell_column("chemical_rate_cancer.translation_capacity").sum() == pytest.approx(4, rel=0.05)


def test_named_translation_activity_capacity_depletion_division_and_replay(tmp_path):
    data, phenotype, chemistry, settings = _model()
    data["options"]["random_seed"] = 17
    data["track_lineage"] = True
    data["overall"].update(dt_diffusion=0.25, dt_mechanics=0.25, dt_phenotype=0.25, max_time=4.5)
    data["save"]["full_data"]["interval"] = 0.5
    phenotype["cycle"]["initial_phase"] = 3
    phenotype["cycle"]["phase_durations"][-1]["value"] = 2
    phenotype["volume"].update(fluid_change_rate=0, nuclear_biomass_change_rate=0, cytoplasmic_biomass_change_rate=0)
    chemistry["species"] = [
        dict(name="aa", initial_fmol=0.05),
        dict(name="ATP", initial_fmol=30, inventory={"adenosine": 1}),
        dict(name="ADP", inventory={"adenosine": 1}),
        dict(name="P", inventory={"P": 1}),
    ]
    chemistry["reactions"] = []
    activity = dict(on_rate_per_min=2, off_rate_per_min=2, initial="on", daughter="inherit")
    settings.update(
        capacity_fmol_residues_per_min=10,
        proteins=[dict(name="P", synthesis_fmol_per_min=1, residues_per_protein=1,
                       energy_per_protein=1, translation_activity=activity)],
        expression_capacities=[dict(name="family", targets=["P"], log_sigma=0.15, rho=1)],
    )

    checkpoint = tmp_path / "translation.pc"
    native_frames = _run(data, tmp_path / "native-yaml", "--checkpoint", checkpoint,
                         "--checkpoint-interval", "3")
    assert checkpoint.is_file()
    assert native_frames[-1].cell_count == 2
    before_division = next(frame for frame in native_frames if frame.simulation_time == 1.5)
    assert before_division.cell_count == 1
    active = before_division.cell_column("translation_active_time_P_min")
    requested = before_division.cell_column("translation_requested_P_fmol")
    multiplier = before_division.cell_column("expression_capacity_P")
    volume_factor = before_division.cell_column("total_volume") / 1000
    assert active.item() > 0
    np.testing.assert_allclose(requested, active * multiplier * volume_factor, rtol=1e-5, atol=1e-8)

    final = Snapshot(tmp_path / "native-yaml" / "final.json")
    daughter_active = final.cell_column("translation_active_time_P_min")
    daughter_requested = final.cell_column("translation_requested_P_fmol")
    daughter_capacity = final.cell_column("expression_capacity_P")
    daughter_volume_factor = final.cell_column("total_volume") / 1000
    granted = final.cell_column("chemical_extent_cancer.synthesize_P")
    assert np.all(daughter_active > 0)
    assert np.all(daughter_requested > 0)
    np.testing.assert_allclose(daughter_requested, daughter_active * daughter_capacity * daughter_volume_factor,
                               rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(daughter_capacity, daughter_capacity[0], rtol=1e-6, atol=1e-8)
    assert float(requested.sum() + daughter_requested.sum()) > float(granted.sum())
    assert float(final.cell_column("chemical_pool_aa").sum()) < 1e-4

    typed = Model(settings=deepcopy(data))
    typed_synthesis = ProteinSynthesis(
        reference_volume_um3=1000,
        capacity_fmol_residues_per_min=10,
        amino_acid_pool="aa",
        energy_pool="ATP",
        spent_energy_pool="ADP",
        proteins=(ProteinProduction(
            name="P", synthesis_fmol_per_min=1, residues_per_protein=1, energy_per_protein=1,
            translation_activity=TranslationActivity(
                on_rate_per_min=2, off_rate_per_min=2, initial="on", daughter="inherit"),
        ),),
        expression_capacities=(ExpressionCapacity(name="family", targets=("P",), log_sigma=0.15, rho=1),),
    )
    typed.get_cell_type("cancer").configure(protein_synthesis=typed_synthesis)
    typed_path = tmp_path / "typed-model.yaml"
    typed_path.write_text(typed.to_yaml())
    typed_folder = tmp_path / "typed-python"
    result = launch(CLI, typed_path, "--run-dir", typed_folder, "--snapshots", "on",
                    "--snapshot-format", "compact", "--capacity", "8")
    assert result.returncode == 0, result.stderr + result.stdout
    typed_final = Snapshot(typed_folder / "final.json")
    assert typed_final.cell_count == 2
    for name in ("chemical_pool_P", "chemical_pool_aa", "translation_active_time_P_min",
                 "translation_requested_P_fmol", "expression_capacity_P",
                 "chemical_extent_cancer.synthesize_P"):
        np.testing.assert_array_equal(typed_final.cell_column(name), final.cell_column(name))

    replay_folder = tmp_path / "replay"
    replay = launch(CLI, tmp_path / "native-yaml.yaml", "--run-dir", replay_folder,
                    "--snapshots", "on", "--snapshot-format", "compact", "--capacity", "8",
                    "--resume", checkpoint)
    assert replay.returncode == 0, replay.stderr + replay.stdout
    replay_final = Snapshot(replay_folder / "final.json")
    for name in ("chemical_pool_P", "chemical_pool_aa", "translation_active_time_P_min",
                 "translation_requested_P_fmol", "expression_capacity_P",
                 "chemical_extent_cancer.synthesize_P"):
        np.testing.assert_array_equal(replay_final.cell_column(name), final.cell_column(name))

    inactive = deepcopy(data)
    inactive_activity = inactive["cell_definitions"][0]["phenotype"]["protein_synthesis"]["proteins"][0][
        "translation_activity"]
    inactive_activity.update(on_rate_per_min=1e-12, initial="off")
    inactive_final = _run(inactive, tmp_path / "translation-inactive")[-1]
    assert float(inactive_final.cell_column("chemical_pool_P").sum()) == pytest.approx(0)
    assert float(inactive_final.cell_column("chemical_pool_aa").sum()) == pytest.approx(0.05)
    assert float(inactive_final.cell_column("translation_active_time_P_min").sum()) == pytest.approx(0)
    assert float(inactive_final.cell_column("translation_requested_P_fmol").sum()) == pytest.approx(0)

    disabled = deepcopy(data)
    disabled_program = disabled["cell_definitions"][0]["phenotype"]["protein_synthesis"]
    disabled_program.pop("expression_capacities")
    disabled_program["proteins"][0].pop("translation_activity")
    disabled_program["proteins"][0]["synthesis_fmol_per_min"] = 0.5
    disabled_final = _run(disabled, tmp_path / "constant-source")[-1]
    assert float(disabled_final.cell_column("chemical_pool_P").sum()) > 0
    assert float(disabled_final.cell_column("chemical_pool_aa").sum()) < 1e-4
    columns = {item["name"] for item in disabled_final.metadata["cells"]["columns"]}
    assert "translation_active_time_P_min" not in columns
    assert "translation_requested_P_fmol" not in columns
    assert "expression_capacity_P" not in columns


def test_loading_checkpoint_blocks_the_late_route_and_resets_at_division(tmp_path):
    data, phenotype, ch, _ = _model()
    del phenotype["protein_synthesis"]
    data["overall"]["max_time"] = 3.5
    ch["species"] += [dict(name="free", initial_fmol=1e-6, inventory={"MCM": 1}),
                      dict(name="loaded", inventory={"MCM": 1}),
                      dict(name="kinase", initial_fmol=1), dict(name="nucleotide", initial_fmol=1)]
    load = dict(name="load", rate=1e-7, phase=0, reactants={"free": 1, "ATP": 1},
                products={"loaded": 1, "ADP": 1})
    ch["reactions"] = [load]
    forks = dict(entry_phase=0, licensed_origins=200, initial_fired_origins=0, template_bp=1e6,
                 nucleotides_per_bp=1, speed_bp_per_min=100, late_kinase="kinase", late_firing_per_mM_min=100,
                 stall_per_min=0, restart_per_min=0, origin_licensing=dict(free_helicase="free",
                     loaded_helicase="loaded", helicases_per_origin=2, minimum_loaded_origins=50))
    ch["replication"] = dict(phase=1, exit_phase=2, nucleotide="nucleotide", forks=forks)
    for label in ("enabled", "loading_off", "checkpoint_off", "inhibited"):
        load["rate"] = 0 if label == "loading_off" else 1e-7
        forks["origin_licensing"]["minimum_loaded_origins"] = 0 if label == "checkpoint_off" else 50
        forks["firing_regulators"] = ([dict(source="species", name="P", units="mM", half=1,
                                            effect="activate", hill=1)] if label == "inhibited" else [])
        frames = _run(data, tmp_path / label)
        for f in frames:
            free, loaded = _values(f, "free", "loaded")
            assert free + loaded == pytest.approx(1e-6, abs=1e-12)
            assert f.cell_column("fired_origins").item() <= loaded * 602214076 / 2 + 1e-4
        assert (frames[0].cell_column("origin_firing_time").item() >= 0) == (label == "checkpoint_off")
        assert (frames[-1].cell_column("dna_nucleotide").item() > 0) == (label in ("enabled", "checkpoint_off"))
        if label == "inhibited":
            assert _values(frames[-1], "loaded")[0] > 0
    phenotype["cycle"]["initial_phase"] = 3
    phenotype["cycle"]["phase_durations"][-1]["value"] = 1
    ch["species"][6]["initial_fmol"] = 1e-6
    first = _run(data, tmp_path / "divide")[0]
    assert first.cell_count == 2
    np.testing.assert_array_equal(first.cell_column("chemical_pool_loaded"), [0, 0])
    np.testing.assert_allclose(first.cell_column("chemical_pool_free"), [1e-6, 1e-6], rtol=1e-6)


def test_homodimer_mass_action_charges_both_monomers(tmp_path):
    data, phenotype, ch, _ = _model()
    del phenotype["protein_synthesis"]
    ch["species"] = [dict(name="P", initial_fmol=2, inventory={"P": 1}),
                     dict(name="pair", inventory={"P": 2})]
    ch["reactions"] = [dict(name="bind", law="mass_action", reactants={"P": 2}, products={"pair": 1}, rate=0.125)]
    frame = _run(data, tmp_path / "pair")[0]
    # 1 pL, 2 fmol, one minute. 0.125 * 2 * 2 = 0.5 fmol of pairs.
    assert _values(frame, "P", "pair") == pytest.approx([1, 0.5])
    ch["reactions"][0]["rate"] = 1
    saturated = _run(data, tmp_path / "limited")[0]
    assert _values(saturated, "P", "pair") == pytest.approx([0, 1])


def test_s_phase_supply_rescues_copying_without_advancing_entry(tmp_path):
    from physicell.study import WellStudy

    profiles = ROOT / "examples/flat_well/profiles"
    study = WellStudy.from_yaml(profiles / "renewal/experiment.yaml#tile")
    for profile in ("fork-recovery", "hdhb-reporter", "rb-renewal", "s-kinase-release"):
        study = study.with_profile(profiles / f"pilot/experiment.yaml#{profile}")
    # A centered mitotic founder gives both daughters a high Rb birth load.
    seed = tmp_path / "mother.csv"
    seed.write_text("x,y,z,type,phase_index,pool_fmol.Rb\n43.5,43.5,0,epithelial,3,0.0014\n")

    for arm in ("control", "kinase", "e2f"):
        case = study.with_profile(profiles / "pilot/experiment.yaml#s-e2f") if arm == "e2f" else study
        data = next(case.resolve()).model.settings
        data["overall"]["max_time"] = 2399.5
        data["medium_schedule"] = [r for r in data["medium_schedule"] if r["time"] < 2400]
        data["save"]["full_data"]["interval"] = 120
        data["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, filename=str(seed))
        chemistry = data["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        reactions = {r["name"]: r for r in chemistry["reactions"]}
        reactions["reduction"]["phase"] = 1
        if arm != "kinase":
            reactions["release_A_CDK2"]["rate"] = 0
        frames = _run(data, tmp_path / arm, timeout=LONG_RUN_TIMEOUT)
        early = next(f for f in frames if f.simulation_time == 960)
        assert early.cell_count == 2
        assert np.all(early.cell_column("origin_firing_time") > 0)
        if arm == "control":
            reference = early
            assert np.all(frames[-1].cell_column("current_phase") == 10)
            continue
        for column in ("ID", "origin_firing_time", "chemical_pool_loaded_MCM"):
            np.testing.assert_array_equal(early.cell_column(column), reference.cell_column(column))
        for column in ("chemical_pool_cyclin_A_CDK", "chemical_pool_phospho_Treslin_TopBP1",
                       "fired_origins", "active_forks", "replication_progress"):
            assert np.all(early.cell_column(column) > reference.cell_column(column)), column
        assert frames[-1].cell_count > 2 or np.all(frames[-1].cell_column("current_phase") == 12)


def test_generation_specific_production_and_grouped_partition(tmp_path):
    data, p, ch, synthesis = _model()
    p["cycle"]["initial_phase"] = 3
    p["cycle"]["phase_durations"][-1]["value"] = 2
    data["overall"]["max_time"] = 4.5
    ch["species"][0]["initial_fmol"] = 100
    ch["species"][1]["initial_fmol"] = 100
    ch["species"].extend([dict(name="message", initial_fmol=0.001), dict(name="tag", initial_fmol=1)])
    ch["reactions"] = [dict(name="daughter", generation=1, rate=1, products={"Q": 1}, external=True)]
    synthesis["proteins"] = [dict(synthesis["proteins"][0], generation=0)]
    ch["division_partition"] = [dict(name="maternal", pools=["message", "tag"],
                                     mode="fixed_fraction", fraction=0.6, orientation="random_sister")]
    path = tmp_path / "split.pc"
    frames = _run(data, tmp_path / "split", "--checkpoint", path, "--checkpoint-interval", "3")
    assert frames[0].cell_count == 1 and frames[-1].cell_count == 2
    assert _values(frames[0], "P", "Q") == pytest.approx([2, 0])
    end = frames[-1]
    msg = end.cell_column("chemical_pool_message")
    np.testing.assert_allclose(sorted(msg), [0.0004, 0.0006], rtol=1e-5)
    np.testing.assert_allclose(msg * 1000, end.cell_column("chemical_pool_tag"), rtol=1e-5)
    assert np.all(end.cell_column("chemical_pool_Q") > 0)
    assert np.all(end.cell_column("chemical_rate_cancer.synthesize_P") == 0)
    for f in _run(data, tmp_path / "replay", "--resume", path):
        original = Snapshot(tmp_path / "split" / f.path.name)
        for key in ("ID", "chemical_pool_message", "chemical_pool_P", "chemical_pool_Q"):
            np.testing.assert_array_equal(f.cell_column(key), original.cell_column(key))
    for label, change in (("duplicate", dict(pools=["message", "message"])), ("energy", dict(pools=["ATP"])),
                          ("invalid", dict(fraction=1.5)), ("unknown", dict(pools=["missing"]))):
        rule = ch["division_partition"][0]
        ch["division_partition"] = [dict(rule, **change)]
        model = tmp_path / (label + ".yaml")
        write_model(data, model)
        assert launch(CLI, "--validate", model).returncode != 0
        ch["division_partition"] = [rule]
    data["track_lineage"] = False
    write_model(data, model)
    assert launch(CLI, "--validate", model).returncode != 0


def test_physical_loading_cap_and_post_replication_checkpoint(tmp_path):
    data, p, ch, _ = _model()
    del p["protein_synthesis"]
    data["overall"]["max_time"] = 3.5
    ch["species"] += [dict(name="free", initial_fmol=1, inventory={"MCM": 1}),
                      dict(name="loaded", inventory={"MCM": 1}), dict(name="kinase", initial_fmol=1)]
    ch["reactions"] = [dict(name="load", rate=0.1, phase=0, reactants={"free": 1, "ATP": 1},
                            products={"loaded": 1, "ADP": 1})]
    loading = dict(free_helicase="free", loaded_helicase="loaded", helicases_per_origin=2, minimum_loaded_origins=1)
    forks = dict(entry_phase=0, licensed_origins=6022141, initial_fired_origins=0, template_bp=1e6,
                 nucleotides_per_bp=1, speed_bp_per_min=100, late_kinase="kinase", late_firing_per_mM_min=100,
                 stall_per_min=0, restart_per_min=0, origin_licensing=loading,
                 firing_regulators=[dict(source="species", name="Q", units="mM", half=1, effect="activate", hill=1)])
    ch["replication"] = dict(phase=1, exit_phase=2, nucleotide="P", forks=forks)
    for limited in (True, False):
        loading["limit_loading"] = limited
        f = _run(data, tmp_path / str(limited))[-1]
        loaded = 2 * forks["licensed_origins"] / 602214076 if limited else 0.4
        assert _values(f, "free", "loaded", "ATP", "ADP") == pytest.approx(
            [1 - loaded, loaded, 6 - loaded, loaded], abs=2e-6)
    p["cycle"]["initial_phase"] = 2
    ch["molecular_checkpoint"] = dict(phase=2, next_phase=3, activity="kinase", pause_mM=0.1,
                                      resume_mM=0.2, commit_mM=0.3, mode="molecular")
    for active in (False, True):
        ch["species"][-1]["initial_fmol"] = int(active)
        f = _run(data, tmp_path / ("g2-" + str(active)))[-1]
        assert f.cell_column("current_phase").item() == (13 if active else 12)


def test_gas_boundary_and_native_receipts(tmp_path):
    from dataclasses import replace

    from physicell.study import GasTransfer, WellStudy

    base = WellStudy.from_yaml(ROOT / "examples/flat_well/study.yaml")
    depth = base.protocol.volumes_ml[0] * 1e12 / base.protocol.area_um2
    gas = GasTransfer(substrate="mitogen", equilibrium_nM=80, interval_min=5,
                      velocity_um_per_min=np.log(2).item() * depth / 5)
    study = replace(base, protocol=replace(base.protocol, gas_transfer=(gas,)))
    root = tmp_path / "gas"
    study.run(root, executable=CLI, backend="integration", revision="test",
              diagnostic=True, capacity=32)
    folder = root / next(study.resolve()).key
    with (folder / "gas_transfer.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 48
    scale = 1000 * study.protocol.volumes_ml[0]
    assert float(rows[2]["after_replacement_fmol"]) == pytest.approx(40 * scale)
    assert float(rows[2]["net_transfer_fmol"]) == pytest.approx(20 * scale)
    assert float(rows[3]["after_replacement_fmol"]) == pytest.approx(60 * scale, rel=1e-5)
