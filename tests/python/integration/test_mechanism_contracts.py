"""Native preparation, resource accounting and stable-ID lifecycle contracts."""

from math import exp

import physicell_api as api
import pytest
from mechanism_cases import (
    DT,
    add_product,
    assert_column,
    assert_same_observations,
    by_id,
    composed_model,
    explicit_model,
    frames,
    lifecycle_model,
    one_voxel,
    run_yaml,
    schema_witnesses,
)
from physicell import Snapshot, composition

UPTAKE = "metabolic_uptake_glucose"
RELEASE = "metabolic_release_product"
MEMORY = "hypoxia_memory"
POOL = "chemical_pool_marker"
REVERSIBLE = "chromatin_reversible_site"
PERSISTENT = "chromatin_persistent_site"
ACCESSIBLE = "chromatin_accessible_site"


def rule(model, directory, cell, signal):
    path = directory / "rules.csv"
    path.write_text(f"{cell},{signal},increases,cycle entry,1,1,1,0\n")
    model.settings["rule_files"] = [{"filename": str(path)}]


@pytest.mark.native
def test_typed_rules_load_before_enabled_files(tmp_path, validate_input):
    model = one_voxel()
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("hct116,pressure,increases,cycle entry,1,1,1,0\n")
    model.settings["rules"] = [
        dict(cell="hct116", signal="pressure", response="increases", behavior="cycle_entry",
             limit=1, half_max=1, hill=1),
    ]
    model.settings["rule_files"] = [
        dict(filename=str(tmp_path / "disabled.csv"), enabled=False),
        dict(filename=str(duplicate)),
        dict(filename=str(tmp_path / "later.csv")),
    ]
    validate_input(model, "duplicate.csv:1: Duplicate signal")
    del model.settings["rule_files"][1:]
    validate_input(model)


@pytest.mark.native
def test_oxidation_release_rule(tmp_path, validate_input):
    model = one_voxel()
    add_product(model)
    metabolism = next(iter(model.settings["cells"].values()))["metabolism"]
    metabolism["membrane"] = {'glucose': {'kin': 1, 'kout': 1}}
    metabolism["oxidation"] = dict(
        substrate="glucose", oxygen="oxygen", product="product", oxygen_per_substrate=1, product_per_substrate=2
    )
    rule(model, tmp_path, "hct116", "metabolic release of product")
    validate_input(model)
    rule(model, tmp_path, "hct116", "metabolic release of oxygen")
    validate_input(model, "No metabolic release of oxygen configured")
    del metabolism["oxidation"]
    rule(model, tmp_path, "hct116", "metabolic release of product")
    validate_input(model, "No metabolic release of product configured")


@pytest.mark.native
def test_inherit_replace_or_clear_metabolism(tmp_path, validate_input):
    model = one_voxel()
    child = api.Cell(name="child", id=1, parent="hct116")
    model.to_object().cells.append(child)
    rule(model, tmp_path, "child", "metabolic uptake of glucose")
    validate_input(model)
    child.traits = api.CellTraits(metabolism=api.Metabolism(uptake=[]))
    validate_input(model, "No metabolic uptake of glucose configured")
    del model.settings["rule_files"]
    validate_input(model)
    child.traits.metabolism = api.Metabolism()
    validate_input(model, "missing required field uptake")


@pytest.mark.native
def test_composed_inputs(validate_input):
    validate_input(composed_model())
    validate_input(explicit_model())


@pytest.mark.native
def test_schema_witnesses(validate_input):
    for source in schema_witnesses():
        validate_input(source)


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
@pytest.mark.parametrize("rate", [100, 0])
def test_parentless_death_updates_both_readers(tmp_path, rate):
    model = one_voxel(steps=3)
    cell = model.settings["cells"]["hct116"]
    assert "parent" not in cell
    cell["death"] = [
        dict(model="apoptosis", rate=rate, parameters={
            "unlysed_fluid_change_rate": 0.25, "nuclear_biomass_change_rate": 0.5,
        }),
        dict(model="apoptosis", parameters={"nuclear_biomass_change_rate": 0}),
        dict(model="necrosis", rate=0),
    ]
    cli = run_yaml(model, tmp_path, "legacy")
    run = model.simulate(output_dir=tmp_path / "python", snapshots=True, snapshot_format="legacy", cell_capacity=8)
    for final in (Snapshot(cli / "final.json"), run.final_snapshot):
        assert final.cell_column("dead").tolist() == [bool(rate)]
        if rate:
            assert_column(final, "fluid_change_rate", "1/min", {0: 0.25})
            assert_column(final, "nuclear_biomass_change_rate", "1/min", {0: 0})


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
@pytest.mark.parametrize("enabled", [True, False])
def test_limited_supply_both_readers(tmp_path, enabled):
    model = composed_model()
    if not enabled:
        composition.require_cell(model, "hct116").traits.metabolism.conversions = None
    cli = run_yaml(model, tmp_path)
    run = model.simulate(output_dir=tmp_path / "python", snapshots=True, snapshot_format="compact", cell_capacity=8)
    columns = [UPTAKE, "chemical_pool_a", "chemical_pool_b"]
    if enabled:
        columns.append(RELEASE)
    assert_same_observations(frames(cli), frames(run.directory), columns)
    initial = Snapshot(cli / "initial.json")
    final = run.final_snapshot
    scale = initial.mesh.voxel_volume / 1000
    supply = initial.substrate("glucose").item() * scale
    assert supply == pytest.approx(2)
    assert final.substrate("glucose").item() == pytest.approx(0)
    assert_column(final, UPTAKE, "fmol/min", {0: supply / (2 * DT), 1: supply / (2 * DT)})
    assert_column(final, "chemical_pool_a", "fmol", {0: 2 - DT, 1: 2 - DT})
    assert_column(final, "chemical_pool_b", "fmol", {0: DT, 1: DT})
    assert final.substrate("product").item() * scale == pytest.approx(1.5 * supply if enabled else 0)
    if enabled:
        assert_column(final, RELEASE, "fmol/min", {0: 6, 1: 6})


@pytest.mark.native
def test_lifecycle_inputs(validate_input):
    validate_input(lifecycle_model())


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
@pytest.mark.parametrize("layout", ["legacy", "compact"])
def test_compaction_reuse_restart_and_division(tmp_path, layout):
    model = lifecycle_model()
    options = dict(snapshots=True, snapshot_format=layout, cell_capacity=8)
    run = model.simulate(output_dir=tmp_path / "original", checkpoint_interval=1, **options)
    initial = Snapshot(run.directory / "initial.json")
    assert_column(initial, REVERSIBLE, "none", {0: 0, 1: 0, 2: 0.3, 3: 0})
    assert_column(initial, MEMORY, "none", {0: 0.1, 1: 0.4, 2: 0.9, 3: 0.4})
    assert_column(initial, POOL, "fmol", {0: 1, 1: 4, 2: 9, 3: 4})
    assert_column(initial, UPTAKE, "fmol/min", dict.fromkeys(range(4), 0))
    saved = frames(run.directory)
    moved = saved[DT]
    assert moved.cell_column("ID").tolist() == [0, 2]
    assert_column(moved, REVERSIBLE, "none", {0: 0, 2: 0.3 * exp(-DT)})
    assert_column(moved, POOL, "fmol", {0: 1, 2: 9 + DT})
    assert_column(moved, MEMORY, "none", {0: 0.1 * exp(-DT), 2: 0.9 * exp(-DT)})
    assert_column(moved, UPTAKE, "fmol/min", {0: 1 / 1.092, 2: 3 * 1.9 / 1.092})
    assert_column(saved[0.75], POOL, "fmol", {0: 1, 2: 9.75, 4: 2})
    assert by_id(saved[0.75], MEMORY)[4] == pytest.approx(0.2 * exp(-DT))
    divided = saved[1.25]
    share = (9 + divided.simulation_time) / 2
    assert_column(divided, POOL, "fmol", {0: 1, 2: share, 4: 2, 5: share})
    reversible = 0.3 * exp(-1.25)
    assert_column(divided, REVERSIBLE, "none", {0: 0, 2: reversible, 4: 0, 5: reversible})
    assert_column(divided, PERSISTENT, "none", {0: 0, 2: 0.2, 4: 0, 5: 0.2})
    assert_column(divided, ACCESSIBLE, "none", {0: 1, 2: 0.8 - reversible, 4: 1, 5: 0.8 - reversible})
    memory = by_id(divided, MEMORY)
    assert memory[2] == memory[5] == pytest.approx(0.9 * exp(-1.25))
    rates = by_id(divided, UPTAKE)
    glucose = saved[1].substrate("glucose").item()
    expected = 3 * (1 + 0.9 * exp(-1)) * glucose / (0.092 + glucose)
    assert rates[2] == pytest.approx(expected)
    assert rates[5] == 0
    assert by_id(saved[1.5], UPTAKE)[5] > 0

    assert run.checkpoint_path is not None
    resumed = model.simulate(output_dir=tmp_path / "restored", resume_from=run.checkpoint_path, **options)
    assert_same_observations(
        {t: frame for t, frame in saved.items() if t > 1}, frames(resumed.directory),
        [POOL, MEMORY, UPTAKE, REVERSIBLE, PERSISTENT, ACCESSIBLE],
    )


@pytest.mark.native
def test_release_requires_same_step_consumption(validate_input):
    model = one_voxel()
    add_product(model)
    metabolism = next(iter(model.settings["cells"].values()))["metabolism"]
    metabolism["membrane"] = {'glucose': {'kin': 1, 'kout': 1}}
    metabolism["oxidation"] = dict(
        substrate="glucose", oxygen="oxygen", product="product", oxygen_per_substrate=1, product_per_substrate=2
    )
    metabolism["conversions"] = [dict(substrate="glucose", product="oxygen", yield_per_uptake=1)]
    validate_input(model, "consumption published later by oxidation")
    metabolism["conversions"] = [dict(substrate="oxygen", product="product", yield_per_uptake=1)]
    validate_input(model, "Oxidation product conflicts")
    metabolism["conversions"] = [dict(substrate="oxygen", product="glucose", yield_per_uptake=1)]
    validate_input(model)
    metabolism["atp"] = dict(
        oxygen="oxygen", lactate="product", p_to_o2=5, leak_weight=0.1,
        atp_linked_fraction=0.7, leak_fraction=0.2, glycolytic_atp_per_lactate=1,
    )
    validate_input(model, "ATP accounting requires release of product")


def type_change_model():
    model = lifecycle_model()
    # A certain first-step transformation retires the survivor's only locus.
    definitions = model.settings["cells"]
    definitions["survivor"]["transformations"] = {"inserted": 1 / DT}
    return model


@pytest.mark.native
def test_type_change_inputs(validate_input):
    validate_input(type_change_model())


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
def test_type_change_retires_locus_by_id(tmp_path):
    model = type_change_model()
    run = model.simulate(output_dir=tmp_path / "python", snapshots=True, snapshot_format="compact", cell_capacity=8)
    saved = frames(run.directory)
    assert_same_observations(frames(run_yaml(model, tmp_path, "legacy")), saved, ["cell_type", REVERSIBLE, PERSISTENT])
    assert by_id(Snapshot(run.directory / "initial.json"), PERSISTENT)[2] == pytest.approx(0.2)
    assert by_id(saved[DT], "cell_type")[2] == 3
    assert by_id(saved[DT], REVERSIBLE)[2] == 0
    assert by_id(saved[DT], PERSISTENT)[2] == 0
    assert by_id(saved[DT], ACCESSIBLE)[2] == 1


def opening_products_model():
    model = composed_model()
    model.duration = DT
    cell = composition.require_cell(model, "hct116")
    composition.extend_chemistry(
        model, cell, species=[api.IntracellularSpecies(name='c', initial_fmol=0)],
        reactions=[api.IntracellularReaction(name='second', law='constant', rate=1, reactants={'b': 1}, products={'c': 1})],
    )
    return model


@pytest.mark.native
def test_opening_products_inputs(validate_input):
    validate_input(opening_products_model())


@pytest.mark.gpu
@pytest.mark.usefixtures("native_extension")
def test_exhausted_source_and_opening_products_both_readers(tmp_path):
    model = opening_products_model()
    run = model.simulate(output_dir=tmp_path / "python", snapshots=True, snapshot_format="compact", cell_capacity=8)
    saved = frames(run.directory)
    pools = ["chemical_pool_a", "chemical_pool_b", "chemical_pool_c"]
    assert_same_observations(frames(run_yaml(model, tmp_path)), saved, [UPTAKE, RELEASE, *pools])
    opening = [2.0, 0.0, 0.0]
    for step in (1, 2):
        frame = saved[step * DT]
        first, second = min(DT, opening[0]), min(DT, opening[1])
        opening = [opening[0] - first, opening[1] + first - second, opening[2] + second]
        for pool, amount in zip(pools, opening, strict=True):
            assert_column(frame, pool, "fmol", {0: amount, 1: amount})
        rate = 1 / DT if step == 1 else 0
        assert_column(frame, UPTAKE, "fmol/min", {0: rate, 1: rate})
        assert_column(frame, RELEASE, "fmol/min", {0: 1.5 * rate, 1: 1.5 * rate})
        assert frame.substrate("product").item() * frame.mesh.voxel_volume / 1000 == pytest.approx(3)
