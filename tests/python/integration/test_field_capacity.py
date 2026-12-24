"""Fields and death models must not alias, regardless of declared field order."""

from copy import deepcopy

import numpy as np
import pytest
from physicell import Model, Snapshot
from renewal_fixtures import paired_study, renewal_with_tracer
from resident_cases import ROOT, launch, read_model, write_model
from resident_well import simulate, table

pytestmark = pytest.mark.gpu


def test_ninth_renewal_field_has_no_effect_until_a_consumer_is_configured(tmp_path):
    for label, study in (("old", paired_study()), ("inert", renewal_with_tracer(active=False)),
                         ("active", renewal_with_tracer())):
        case = next(study.resolve())
        path, folder = tmp_path / f"{label}.yaml", tmp_path / label
        path.write_text(case.model.to_yaml())
        final = simulate(path, folder)
        if label == "old":
            original = final
            assert len(final.substrates) == 8
            continue
        assert len(final.substrates) == 9
        for field in original.substrates:
            np.testing.assert_array_equal(original.substrate(field.name), final.substrate(field.name))
        for name in ("ID", "current_phase", "total_volume", "death_rates", "dead", "replication_progress",
                     "atp_total", "intracellular_drug", "chemical_pool_dCTP"):
            np.testing.assert_array_equal(original.cell_column(name), final.cell_column(name))
        for log in ("lineage.csv", "cell_fate.csv"):
            assert table(tmp_path / "old" / log) == table(folder / log)
        if label == "active":
            early = Snapshot(folder / "output00000001.json")
            amounts = early.well_material_fmol()
            assert amounts["intracellular"]["chemical_pool_retained_tracer"] > 0
            assert amounts["intracellular"]["membrane_tracer"] > 0
            assert (amounts["field"]["tracer"] + amounts["intracellular"]["membrane_tracer"]
                    + amounts["intracellular"]["chemical_pool_retained_tracer"]) == pytest.approx(10, rel=2e-6)
        else:
            np.testing.assert_allclose(final.substrate("tracer"), 0.01)


def two_types(tmp_path):
    settings = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#attachment")
    del settings["plate_washes"], settings["medium_schedule"]
    settings["overall"].update(max_time=2.5)
    fields = settings["microenvironment_setup"]["substrates"]
    tracer = fields.pop(0)
    for i in range(7):
        fields.append({**deepcopy(fields[0]), "name": f"signal{i}"})
    fields.append(tracer)
    first, other = settings["cell_definitions"]
    sensor = first["phenotype"]
    sensor["metabolism"]["membrane"][0].update(kin=2, initial_concentration=0)
    sensor["intracellular_chemistry"]["species"][1]["initial_fmol"] = 0
    sensor["intracellular_chemistry"]["reactions"] = [
        dict(name="convert", law="first_order", driver="tracer_in", rate=1,
             reactants={"tracer_in": 1}, products={"retained": 1})]
    other["phenotype"]["metabolism"] = deepcopy(sensor["metabolism"])
    other["phenotype"]["metabolism"]["membrane"][0].update(kin=0)
    positions = tmp_path / "cells.csv"
    positions.write_text("x,y,z,type,signal6 secretion,signal2 uptake,apoptosis,necrosis\n"
                         "25,50,0,suspended,1.2,0.5,0.00001,0.00002\n75,50,0,bound,0.2,0,0.00003,0.00004\n")
    settings["initial_conditions"]["cell_positions"] = dict(type="csv", enabled=True, folder=str(tmp_path), filename=positions.name)
    return settings


def test_order_independent_selective_uptake_and_two_death_rates_across_replay(tmp_path):
    model = two_types(tmp_path)
    for order in ("original", "reversed"):
        fields = model["microenvironment_setup"]["substrates"]
        if order == "reversed":
            fields.reverse()
        path = tmp_path / f"{order}.yaml"
        write_model(model, path)
        folder = tmp_path / order
        state = tmp_path / f"{order}.pc"
        final = simulate(path, folder, "--checkpoint", state, "--checkpoint-interval", "2")
        replay = simulate(path, tmp_path / (order + "-resume"), "--resume", state)
        np.testing.assert_array_equal(final.cells(), replay.cells())
        np.testing.assert_array_equal(final.fields(), replay.fields())
        names = [s.name for s in final.substrates]
        for frame in (Snapshot(folder / "initial.json"), final):
            np.testing.assert_allclose(frame.cell_column("death_rates"), [[1e-5, 2e-5], [3e-5, 4e-5]])
            np.testing.assert_allclose(frame.cell_column("secretion_rates")[:, names.index("signal6")], [1.2, 0.2])
            np.testing.assert_allclose(frame.cell_column("uptake_rates")[:, names.index("signal2")], [0.5, 0])
        product = final.cell_column("chemical_pool_retained")
        assert product[0] > 0 and product[1] == 0
        amounts = final.well_material_fmol()
        assert (amounts["field"]["tracer"] + amounts["intracellular"]["membrane_tracer"]
                + amounts["intracellular"]["chemical_pool_retained"]) == pytest.approx(10, rel=2e-6)
        if order == "original":
            reference = final
        else:
            for name in names:
                np.testing.assert_array_equal(reference.substrate(name), final.substrate(name))
            np.testing.assert_array_equal(reference.cell_column("chemical_pool_retained"), product)


def test_many_fields_leave_the_buffer_component_limit_independent(tmp_path):
    model = read_model(ROOT / "tests/fixtures/wells/experiment.yaml#liquid")
    del model["well_fluid"]
    fields = model["microenvironment_setup"]["substrates"]
    fields.extend({**deepcopy(fields[0]), "name": f"solute{i}"} for i in range(34))
    path = tmp_path / "wide.yaml"
    path.write_text(Model(settings=model).to_yaml())
    assert len(simulate(path, tmp_path / "culture").substrates) == 36
    model["buffer_model"] = dict(acid_field="tracer", initial_ph=7, water_p_kw=14,
                                 components=[dict(name=f"b{i}", kind="closed", pka=7, total_mM=1) for i in range(9)])
    write_model(model, path)
    rejected = launch(ROOT / "project_gpu", "--validate", path)
    assert rejected.returncode and "buffer" in (rejected.stderr + rejected.stdout).lower()
