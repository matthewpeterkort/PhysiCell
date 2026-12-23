import csv
import math
from pathlib import Path

import pytest

from examples.flat_well.variation import comparison, conserved_amount, first_differences


@pytest.mark.parametrize("challenge, target, mean, count", [
    ("bax", "BAX", 0.0002, 8), ("transcript", "CCND1_mRNA", 0.001, 4), ("capture", "BAX", 0.0002, 8),
])
def test_variation_holds_inventory_and_treatment_fixed(tmp_path, challenge, target, mean, count):
    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    plate = tmp_path / "plate.csv"
    plate.write_text("x,y,z,type\n" + "".join(f"{i + 1},5,0,epithelial\n" for i in range(64)))
    arms = dict(comparison(tmp_path, plate, tmp_path, challenge, seeds=(17,)))
    assert len(arms) == count
    plates = {}
    for label, study in arms.items():
        vehicle, drug = study.resolve()
        assert vehicle.seed == drug.seed == 17
        assert vehicle.plating_sha256 == drug.plating_sha256
        assert drug.well.doses_nM == {"drug": 10}
        with open(drug.positions, newline="") as stream:
            rows = list(csv.DictReader(stream))
        amounts = [float(r["pool_fmol." + target]) for r in rows]
        assert math.fsum(amounts) == pytest.approx(mean * 64, rel=1e-12)
        assert [int(r["x"]) for r in rows] == list(range(1, 65))
        assert (len(set(amounts)) > 1) == label.startswith("lognormal")
        mode = label.split("-")[0]
        assert plates.setdefault(mode, drug.plating_sha256) == drug.plating_sha256
        settings = drug.model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
        share, = settings["division_partition"]
        assert share["pools"] == [target]
        assert (len(share["shares"]) > 1) == ("-empirical" in label)
        if target == "BAX":
            rate = next(r["rate"] for r in settings["reactions"] if r["name"] == "recruit_BAX")
            assert (rate == 0) == label.endswith("-blocked")
        assert "division_partition" in drug.model.to_yaml()


def test_first_observed_difference_excludes_reused_id(tmp_path):
    (tmp_path / "lifetimes.csv").write_text(
        "cell_id,parent_id,parent_generation,start_min,end_min\n"
        "1,,,0,3\n1,1,0,3,10\n2,1,0,3,20\n1,1,1,10,20\n3,1,1,10,20\n")
    (tmp_path / "cell_readouts.csv").write_text(
        "time,ID,dead,X,Y\n4,1,0,1,0\n4,2,0,3,0\n8,1,0,1,0\n8,2,0,3,1\n"
        "10,1,0,5,8\n10,2,0,3,1\n10,3,0,5,8\n")
    a, b = first_differences(tmp_path, ["X", "Y"])
    assert (a["first_difference_min_X"], a["first_difference_min_Y"]) == (4, 8)
    assert a["last_common_sample_min"] == 8
    assert b["first_common_sample_min"] == 10 and b["first_difference_min_X"] is None


def test_inventory_counts_bound_and_removed_material_once(tmp_path):
    (tmp_path / "material.csv").write_text(
        "time_min,compartment,quantity,fmol\n0,intracellular,chemical_pool_X,5\n"
        "0,intracellular,chemical_pool_XX,0\n1,intracellular,chemical_pool_X,1\n"
        "1,intracellular,chemical_pool_XX,1\n1,removed,chemical_pool_XX,1\n"
        "1,reaction_extent,chemical_extent_dimerize,2\n")
    chemistry = {"species": [{"name": "X", "inventory": {"X": 1}}, {"name": "XX", "inventory": {"X": 2}}]}
    first, last = conserved_amount(tmp_path, chemistry, "X")
    assert first["initial_fmol"] == 5
    assert (last["cellular_fmol"], last["removed_fmol"], last["residual_fmol"]) == (3, 2, 0)


def test_grouped_enzyme_history_and_combined_challenge_share_founders(tmp_path):
    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    plate = tmp_path / "plate.csv"
    plate.write_text("x,y,z,type\n" + "".join(f"{i + 1},5,0,epithelial\n" for i in range(64)))
    plates = set()
    for name in ("enzyme_history", "stress_response"):
        study = dict(comparison(tmp_path, plate, tmp_path / name, name, seeds=(17,)))["lognormal-empirical"]
        for case in study.resolve():
            plates.add(case.plating_sha256)
            chemistry = case.model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
            grouped = chemistry["division_partition"][0]
            assert set(grouped["pools"]) == {"active_MRE11", "active_dCK"}
            assert all(sum(row.values()) == pytest.approx(1) for row in grouped["shares"])
            if name == "stress_response":
                assert chemistry["chromatin"][0]["name"] == "D1"
                assert {"tolerance", "remodeling", "repriming"} <= chemistry["replication"]["forks"].keys()
            assert "activation_repair" in case.model.to_yaml()
    assert len(plates) == 1


def test_s_reserve_preserves_phase_inventory_and_non_s_founders(tmp_path):
    base = Path(__file__).resolve().parents[3] / "examples/flat_well"
    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    plate = base / "variation_plate.csv"
    studies = dict(comparison(tmp_path, plate, tmp_path, "response", config=base / "damage-response.yaml",
                              reserve_min=1, control="no_activation", seeds=(17,)))
    a, b = studies["lognormal-empirical"].resolve()
    assert a.plating_sha256 == b.plating_sha256
    chemistry = b.model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    assert next(r["rate"] for r in chemistry["reactions"] if r["name"] == "first_phosphate") == 0
    with plate.open() as stream, (tmp_path / "opening-reserve.csv").open() as result:
        for original, row in zip(csv.DictReader(stream), csv.DictReader(result), strict=True):
            assert original.items() <= row.items()
            expected = 2 * 5000 * 1200 / 602214076 if row["phase_index"] == "1" else 0
            for pool, coefficient in {"dATP": 0.59, "dTTP": 0.59, "dCTP": 0.41, "dGTP": 0.41}.items():
                assert float(row[f"pool_fmol.{pool}"]) == pytest.approx(expected * coefficient)


@pytest.mark.parametrize("arm", ["p16", "oxidative", "chromatin", "combined"])
def test_rechallenge_switches_only_at_selected_exchange(arm):
    from examples.flat_well.rechallenge import rechallenge

    config = Path(__file__).resolve().parents[3] / "examples/flat_well/rechallenge.yaml"
    study = rechallenge(config, arm, 1680, isolate=arm in {"oxidative", "combined"})
    maintained, released = study.resolve()
    assert maintained.plating_sha256 == released.plating_sha256
    first, second = study.protocol.exchanges
    assert first.time_min == 240 and second.time_min == 1680
    for key, dose in released.well.doses_nM.items():
        assert dose > 0 and maintained.well.doses_nM[key] == 0
        assert first.fresh_nM[key] == 0 and second.fresh_nM[key] == "dose"


def test_selected_protocol_wells_keep_vehicle_and_catalytic_feedback(tmp_path):
    base = Path(__file__).resolve().parents[3] / "examples/flat_well"
    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    studies = dict(comparison(tmp_path, base / "variation_plate.csv", tmp_path, "response",
                              config=base / "damage-response.yaml", control="gross_plate1_fit",
                              wells=["R1-T2", "R1-T6"], seeds=(17,)))
    cases = list(studies["lognormal-empirical"].resolve())
    assert [case.well.doses_nM["drug"] for case in cases] == [0, 0.25, 10]
    assert len({case.plating_sha256 for case in cases}) == 1
    chemistry = cases[2].model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]
    reactions = {r["name"]: r for r in chemistry["reactions"]}
    first = reactions["first_phosphate"]
    assert first["law"] == "enzyme" and first["catalyst"] == "active_dCK"
    assert first["inhibitor"] == "dCTP" and first["reactants"]["ATP"] == 1
    assert studies["lognormal-empirical"].observation.reporter["threshold"] == 0.749
    assert first["inhibition_half_mM"] == 0.4
    assert not first["regulators"]
    assert first["rate"] == pytest.approx(0.37 * 60)
    assert first["half_mM"] == pytest.approx(22 / 1000)
    assert reactions["HDHB_export_by_cyclin_E"]["rate"] < reactions["HDHB_export_by_cyclin_A"]["rate"]


@pytest.mark.parametrize("profiles", [
    ("procaspase-renewal", "procaspase3-renewal", "pcna-p21"),
    ("procaspase-renewal", "partial-protein-supply", "procaspase3-renewal", "gross-cleavage-fit"),
    ("procaspase-renewal", "p21-source-off"),
    ("procaspase-renewal", "p53-activity", "p53-transactivation-off"),
])
def test_diagnostic_profile_overlays_preserve_fitted_exposure_and_record_sources(tmp_path, profiles):
    base = Path(__file__).resolve().parents[3] / "examples/flat_well"
    (tmp_path / "concentrations.csv").write_text("Gemcitabine,0,0.25,1,2.5,5,10,30,100\n")
    paths = [base / "profiles/components" / (name + ".yaml") for name in profiles]
    study = dict(comparison(tmp_path, base / "variation_plate.csv", tmp_path, "response",
                            config=base / "damage-response.yaml", control="gross_plate1_fit",
                            add_profiles=paths, readouts=["chemical_pool_pro9"], seeds=(17,)))["lognormal-empirical"]
    control, treated = study.resolve()
    assert control.plating_sha256 == treated.plating_sha256
    assert treated.well.doses_nM == {"drug": 10}
    assert study.observation.reporter["threshold"] == 0.749
    assert "chemical_pool_pro9" in study.observation.cell_readouts
    assert all(str(p) in study.files for p in paths)
    phenotype = treated.model.settings["cell_definitions"][0]["phenotype"]
    proteins = {p["name"]: p for p in phenotype["protein_synthesis"]["proteins"]}
    chemistry = phenotype["intracellular_chemistry"]
    reactions = {r["name"]: r for r in chemistry["reactions"]}
    assert reactions["first_phosphate"]["inhibition_half_mM"] == 0.4
    expected = 0.000075 if "partial-protein-supply" in profiles else 0.0003
    assert proteins["pro9"]["synthesis_fmol_per_min"] * 1440 == pytest.approx(expected)
    if "gross-cleavage-fit" in profiles:
        assert proteins["p21"]["synthesis_fmol_per_min"] == pytest.approx(2e-7)
        assert chemistry["intrinsic_apoptosis"]["target_sites"] == 4
        assert chemistry["intrinsic_apoptosis"]["mode"] == "last_site_cleavage"
        assert chemistry["intrinsic_apoptosis"]["cleavage_per_mM_min"] == pytest.approx(1.0393016023857784)
    elif "pcna-p21" in profiles:
        assert "Cdt2_degrades_p21" in proteins["p21"]["degradation_reactions"]
        assert reactions["Cdt2_degrades_p21"]["phase"] == 1
        assert proteins["pro3"]["synthesis_fmol_per_min"] * 1440 == pytest.approx(0.0006)
    elif "p21-source-off" in profiles:
        assert proteins["p21"]["synthesis_fmol_per_min"] == 0
        assert proteins["BH3"]["regulators"][0]["name"] == "p53"
    else:
        assert reactions["activate_p53"]["rate"] == 0
        assert all(proteins[name]["regulators"][0]["name"] == "active_p53" for name in ("p21", "BH3"))


def test_death_intervals_keep_pre_exchange_deaths_and_count_each_lifetime(tmp_path):
    from types import SimpleNamespace

    from examples.flat_well.variation import death_intervals

    protocol = SimpleNamespace(treatment_min=10, end_min=40,
                               exchanges=[SimpleNamespace(time_min=t) for t in (10, 20, 30)])
    (tmp_path / "lifetimes.csv").write_text(
        "cell_id,generation,death_min,disposal_min\n1,0,,\n1,1,25,32\n2,0,10,16\n3,0,20,22\n")
    (tmp_path / "reconciliation.csv").write_text("time_min,death_onset\n40,3\n")
    intervals = list(death_intervals(tmp_path, protocol))
    assert [row["deaths"] for row in intervals] == [1, 1, 1, 0]
    assert [row["start_since_dosing_min"] for row in intervals] == [-10, 0, 10, 20]
    assert intervals[2]["first_death_min"] == 25
    assert intervals[-1]["last_death_min"] is None
    (tmp_path / "reconciliation.csv").write_text("time_min,death_onset\n40,4\n")
    with pytest.raises(ValueError, match="reconcile"):
        list(death_intervals(tmp_path, protocol))

