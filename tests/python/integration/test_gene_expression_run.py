"""Separate promoter switching, transcript survival and translation in a cycling cell."""

from dataclasses import replace
from math import exp

import numpy as np
import pytest
from physicell import GeneExpression, Model, Snapshot
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table, values

pytestmark = pytest.mark.gpu
MODEL = ROOT / "tests/fixtures/wells/native/gene_expression.yaml"
RNA = "transcript_molecules_cyclin_RNA"
ACTIVE = "promoter_on_cyclin_RNA"
TIME = "transcription_active_time_cyclin_RNA_min"
DEMAND = "transcription_requested_cyclin_RNA_fmol"
N = 602_214_076


def expression(model):
    return model.settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]


def run(model, folder, *args):
    path = folder.with_suffix(".yaml")
    path.write_text(model.to_yaml())
    return simulate(path, folder, *args)


def test_promoter_cue_decay_and_translation_have_separate_effects(tmp_path):
    def arm(label, *, on=False, preload=0, loss=0, translate=True, cue=True, half_life=None):
        model = Model.from_yaml(MODEL, input_root=ROOT)
        cell = model.get_cell_type("cancer")
        chemistry = cell.phenotype.intracellular_chemistry.with_reaction_rates({"decay": loss})
        gene, = chemistry.gene_expression
        assert isinstance(gene, GeneExpression)
        switch = replace(gene, initial="on" if on else "off", initial_molecules=preload,
                         on_rate_per_min=0, off_rate_per_min=0)
        cell.configure(intracellular_chemistry=replace(chemistry, gene_expression=(switch,)))
        synthesis = cell.phenotype.protein_synthesis
        target, = synthesis.proteins
        if not translate:
            target = replace(target, synthesis_fmol_per_min=0)
        if half_life is not None:
            target = replace(target, half_life_min=half_life, recycling_fraction=1)
        cell.configure(protein_synthesis=replace(synthesis, proteins=[target]))
        if not cue:
            model.settings["microenvironment_setup"]["substrates"][0]["initial_condition"] = 0
        model.settings["overall"]["max_time"] = 8.5
        return run(model, tmp_path / label)

    off = arm("off")
    released = arm("released", on=True)
    residual = arm("residual", preload=120)
    eroded = arm("eroded", preload=120, loss=1000)
    turnover = arm("turnover", preload=120, half_life=0.25)
    blocked = arm("blocked", on=True, translate=False)
    cue_free = arm("no-cue", on=True, cue=False)
    assert values(off, RNA) == values(eroded, RNA) == values(cue_free, RNA) == [0]
    assert values(residual, RNA) == values(turnover, RNA) == [120]
    assert values(turnover, "chemical_pool_cyclin") < values(residual, "chemical_pool_cyclin")
    assert values(turnover, "chemical_pool_aa") > values(residual, "chemical_pool_aa")
    assert values(turnover, "chemical_pool_ATP") == pytest.approx(values(residual, "chemical_pool_ATP"))
    assert values(released, RNA) == values(blocked, RNA) and values(blocked, RNA)[0] > 0
    assert values(cue_free, TIME) == values(released, TIME) == [9]
    for frame in (released, residual):
        assert values(frame, "chemical_pool_active")[0] > 0.004
        assert values(frame, "replication_progress")[0] > 0
    for frame in (off, eroded, blocked, cue_free):
        assert values(frame, "replication_progress") == [0]
    assert 0 < values(eroded, "chemical_pool_active")[0] < 0.004
    assert values(blocked, "chemical_pool_active") == [0]


def test_burst_cost_inheritance_and_replay(tmp_path):
    checkpoint = tmp_path / "gene.pc"
    folder = tmp_path / "gene"
    final = simulate(MODEL, folder, "--checkpoint", checkpoint, "--checkpoint-interval", "13")
    replay = simulate(MODEL, tmp_path / "resumed", "--resume", checkpoint)
    assert len(table(folder / "lineage.csv")) == 1
    assert values(final, "dead") == [0, 0]
    assert values(final, RNA)[0] != values(final, RNA)[1]
    for name in (ACTIVE, TIME, DEMAND, RNA, "chemical_pool_active", "chemical_pool_ATP", "current_phase"):
        np.testing.assert_array_equal(replay.cell_column(name), final.cell_column(name))
    for path in sorted(folder.glob("output*.json")):
        frame = Snapshot(path)

        def total(name):
            return sum(values(frame, name))

        made = total("chemical_extent_cancer.transcribe")
        lost = total("chemical_extent_cancer.decay")
        protein = total("chemical_pool_cyclin") + total("chemical_pool_active")
        assert total(RNA) == pytest.approx((made - lost) * N, abs=0.004)
        assert total("chemical_pool_NTP") + 1000 * made == pytest.approx(0.01, abs=1e-7)
        assert total("chemical_pool_NMP") == pytest.approx(1000 * lost, abs=1e-8)
        assert total("chemical_pool_CDK2") + total("chemical_pool_active") == pytest.approx(0.01, abs=1e-7)
        assert total("chemical_pool_aa") + 200 * protein == pytest.approx(40, abs=1e-4)
        assert total("chemical_pool_ATP") + 800 * protein + 100 * made == pytest.approx(80, abs=2e-4)
        assert total("chemical_pool_ADP") == pytest.approx(800 * protein + 100 * made, abs=2e-4)
        if frame.cell_count == 2 and total(TIME) == 0:
            assert len(set(values(frame, ACTIVE))) == 1


def test_one_precursor_grant_inserted_pool_and_legacy_continuous_control(tmp_path):
    model = Model.from_yaml(MODEL, input_root=ROOT)
    ch = expression(model)
    ch["gene_expression"][0].update(on_rate_per_min=0, off_rate_per_min=0)
    ch["reactions"][1]["rate"] = 0
    ch["species"][0]["initial_fmol"] = 1500 / N
    model.settings["overall"]["max_time"] = 2.5
    model.settings["cell_definitions"][0]["phenotype"].pop("protein_synthesis")
    extra = tmp_path / "RNA.csv"
    extra.write_text(f"x,y,z,type,pool_fmol.cyclin_RNA\n10,0,0,cancer,{17 / N}\n")
    model.settings["cell_insertions"] = [dict(time=2, positions=str(extra))]
    actual = run(model, tmp_path / "counted")
    assert values(actual, RNA) == [1, 18]
    assert values(actual, TIME) == [3, 1]
    np.testing.assert_allclose(actual.cell_column("chemical_pool_NTP") * N, 500, atol=0.01)
    ch.pop("gene_expression")
    continuous = run(model, tmp_path / "continuous")
    np.testing.assert_allclose(continuous.cell_column("chemical_pool_cyclin_RNA") * N, [1.5, 18.5], atol=0.001)


@pytest.mark.parametrize("change", [{"on_rate_per_min": -1}, {"daughter_fraction": 1.1}, {"initial_molecules": 0.5},
                                     {"decay": "bind"}, {"initial": "stationary", "off_rate_per_min": 0, "on_rate_per_min": 0}])
def test_invalid_gene_inputs_use_both_paths(tmp_path, change):
    settings = read_model(MODEL)
    settings["cell_definitions"][0]["phenotype"]["intracellular_chemistry"]["gene_expression"][0].update(change)
    path = tmp_path / "bad.yaml"
    write_model(settings, path)
    with pytest.raises(ValueError):
        Model.from_yaml(path)
    assert launch(ROOT / "project_gpu", "--validate", path, timeout=30).returncode != 0


def test_stationary_promoters_and_substep_refinement(tmp_path):
    size, duration = 512, 4
    path = tmp_path / "plate.csv"
    path.write_text("x,y,z,type\n" + "0,0,0,cancer\n" * size)
    model = Model.from_yaml(MODEL, input_root=ROOT)
    model.settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=path.name)
    model.settings["overall"]["max_time"] = duration - 0.5
    chemistry = expression(model)
    chemistry["gene_expression"][0]["initial"] = "stationary"
    model.settings["cell_definitions"][0]["phenotype"].pop("protein_synthesis")
    duty = 0.3 / (0.3 + 0.15)
    rate = 1e-7 * N * duty / 2
    limit = rate * (1 - exp(-0.2 * duration)) / 0.2
    errors = []
    for steps in (1, 4, 16):
        chemistry["substeps"] = steps
        output = tmp_path / f"s{steps}"
        model_path = output.with_suffix(".yaml")
        model_path.write_text(model.to_yaml())
        result = launch(ROOT / "project_gpu", model_path, "--run-dir", output, "--snapshots", "on",
                        "--snapshot-format", "compact", "--capacity", str(size), timeout=120)
        assert result.returncode == 0, result.stderr
        frame = Snapshot(output / "final.json")
        expected = rate / steps * (1 - exp(-0.2 * duration)) / (1 - exp(-0.2 / steps))
        assert np.mean(values(frame, TIME)) == pytest.approx(duration * duty, abs=0.2)
        observed = np.mean(values(frame, RNA))
        assert observed == pytest.approx(expected, abs=5)
        errors.append(abs(observed - limit))
    assert errors[-1] < errors[0]

def test_promoter_history_follows_a_wash_survivor_and_stops_on_death(tmp_path):
    model = Model.from_yaml(ROOT / "tests/fixtures/wells/native/attachment.yaml", input_root=ROOT)
    ch = expression(model)
    ch["species"].append(dict(name="RNA"))
    ch["reactions"] = [dict(name="write", rate=1e-7, products={"RNA": 1}, external=True),
                       dict(name="clear", law="first_order", driver="RNA", rate=0.1, reactants={"RNA": 1}, external=True)]
    ch["gene_expression"] = [dict(transcript="RNA", synthesis="write", decay="clear", initial_molecules=37,
                                   on_rate_per_min=1, off_rate_per_min=1, initial="on",
                                   daughter="stationary", daughter_fraction=0.5)]
    washed = run(model, tmp_path / "wash")
    assert values(washed, "ID") == [1]
    model.settings.pop("plate_washes")
    kept = run(model, tmp_path / "kept")
    for name in ("promoter_on_RNA", "transcript_molecules_RNA", "transcription_active_time_RNA_min"):
        assert values(washed, name) == [values(kept, name)[1]]
    for cell in model.settings["cell_definitions"]:
        cell["phenotype"]["death"] = [{"name": "apoptosis", "code": 100, "death_rate": 1000},
                                        {"name": "necrosis", "code": 101, "death_rate": 0}]
    dead = run(model, tmp_path / "dead")
    first = Snapshot(tmp_path / "dead/output00000001.json")
    assert values(first, "dead") == [1, 1]
    for name in ("transcript_molecules_RNA", "transcription_active_time_RNA_min"):
        assert values(dead, name) == values(first, name)


def test_induced_marker_wanes_but_committed_progeny_keep_converting(tmp_path):
    source = ROOT / "tests/fixtures/wells/native/commitment.yaml"
    state = tmp_path / "identity.pc"
    first = {}
    for arm in ("committed", "transient", "no-cue"):
        model = Model.from_yaml(source, input_root=ROOT)
        if arm == "transient":
            model.settings.pop("cell_rules")
        if arm == "no-cue":
            model.settings["medium_schedule"][0]["concentration"] = 0
        folder = tmp_path / arm
        final = run(model, folder, "--checkpoint", state, "--checkpoint-interval", "12")
        first[arm] = sum(values(Snapshot(folder / "output00000004.json"), "chemical_pool_induced"))
        assert max(values(final, "chemical_pool_induced")) < 1e-7
        assert final.cell_count == 4
        assert len(table(folder / "lineage.csv")) == 3
        assert values(final, "cell_type") == [int(arm == "committed")] * 4
        if arm == "committed":
            replay = simulate(folder.with_suffix(".yaml"), tmp_path / "resumed", "--resume", state)
            # The new type is visible by minute 3. Its new reaction begins at the next step.
            for key in ("ID", "cell_type", "chemical_pool_product", "chemical_pool_reserve"):
                np.testing.assert_array_equal(replay.cell_column(key), final.cell_column(key))
            assert min(values(final, "chemical_rate_committed.conversion")) > 0
            expected = 1 - (1 - 0.04 / 4) ** (17 * 4)
            assert sum(values(final, "chemical_pool_product")) == pytest.approx(expected, abs=1e-6)
        else:
            assert sum(values(final, "chemical_pool_product")) == 0
        for path in folder.glob("output*.json"):
            frame = Snapshot(path)
            for a, b in (("induced", "basal"), ("product", "reserve")):
                amount = sum(values(frame, "chemical_pool_" + a)) + sum(values(frame, "chemical_pool_" + b))
                assert amount == pytest.approx(1, abs=2e-6)
    assert first["committed"] == first["transient"] > first["no-cue"] == 0


def test_inherited_pairs_and_founder_shuffle(tmp_path):
    import inheritance_cases as study
    from physicell.study_profiles import read_input
    from well_cases import run_case

    config = read_input(study.CONFIG)
    config["seeds"] = config["seeds"][:1]
    output = tmp_path / "history"
    for arm, model, variable in study.models(config, output):
        if arm.startswith("shuffled") or variable != ("joint" in arm):
            continue
        folder = output / arm
        run_case(folder, ROOT / "project_gpu", model, config["capacity"])
        rows, sisters, mothers = study.trace(folder, config, variable)
        pairs = list(study.contrasts(config, rows, sisters, mothers))
        for gen in (1, 2):
            group = [p for p in pairs if p["generation"] == gen]
            assert any(p["unrelated_births"] for p in group)
            assert all(p["max_error_fmol"] < 5e-11 for p in group)
            assert any(p["s_entry_difference_min"] for p in group) == variable
            assert any(p["sister_difference_inducer"] > 0 for p in group) == variable
            assert any(p["sister_difference_capacity"] > 0 for p in group) == variable
        assert any(not r["marked"] for r in rows)
    frozen, shuffled = (table(output / name) for name in ("frozen.csv", "shuffled.csv"))
    for field in config["founders"]["fields"]:
        assert sorted(x[field] for x in frozen) == sorted(x[field] for x in shuffled)
    assert frozen != shuffled
