"""Regression cases for publication, resident owners and the legacy migration ledger."""

from collections import Counter

import pytest

from scripts import check_state
from scripts.check_boundaries import violations as include_errors
from scripts.check_state import violations

POP = "src/core/simulation/population/"
STATE = POP + "state.h"
OWNERS = "src/core/simulation/intracellular/state/owners.h"
WRITER = "src/core/io/snapshot/"
TICK = POP + "timestep.cpp"
TRANSPORT = POP + "transport/advance.cpp"
STEPS = "advance_plate(p); advance_transport(p); advance_intracellular_chemistry(p); advance_phenotype(p); advance_mechanics(p);"


@pytest.mark.parametrize(("rule", "path", "source"), [
    ("PC203", TICK, "void helper(){advance_transport(p);}"),
    ("PC203", TRANSPORT, "void other(){update_hypoxia(space);}"),
    ("PC203", TICK, "void advance_resident_cells(){" + STEPS + "advance_mechanics(p);}"),
    ("PC203", TICK, "void advance_resident_cells(){" + STEPS.replace("advance_transport(p);", "") + "}"),
    ("PC203", TICK, "void advance_resident_cells(){" + STEPS.replace("advance_transport(p);", "")
     + "advance_transport(p);}"),
    ("PC401", STATE, "struct resident_view { real* memory; };"),
    ("PC401", STATE, "struct resident_view { double* pressure; };"),
    ("PC401", STATE, "struct resident_seed { real radius, memory[3]; };"),
    ("PC401", STATE, "struct gpu_resident_cells { device_buffer<real> memory{}; };"),
    ("PC401", POP + "snapshot.h", "struct resident_snapshot { std::vector<real> memory; };"),
    ("PC401", "simulation/population_records.h", "struct resident_cell { unsigned int width; };"),
    ("PC401", "intracellular/state/resident.h", "struct resident_chemistry { Kokkos::View<real*> raw; };"),
    ("PC401", OWNERS, "struct chemistry_state { resident_memory memory; };"),
    ("PC401", POP + "storage/column_setup.h", "view.raw = columns.allocate<real>(slots);"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "view.memory[to] = view.memory[from];"),
    ("PC402", POP + "lifecycle/division/daughter.h", "view.chemistry.chromatin.states[to * width] = x;"),
    ("PC402", POP + "phenotype/cycle/type_change.h", "view.chemistry.persistent.chromatin.row(i)[j] = x;"),
    ("PC402", POP + "output/restart/checkpoint.cpp", "stream.column(view.new_memory, n);"),
    ("PC402", POP + "output/capture/snapshot.cpp", "download_bytes(dest, owner.raw, bytes);"),
    ("PC403", WRITER + "snapshot.cpp", 'add("hypoxia_memory", "none", 1);'),
    ("PC403", WRITER + "snapshot.cpp", "add(prefix + dynamic(i), units, 1);"),
    ("PC403", WRITER + "snapshot_cells.cpp", "value(snapshot.metabolic_rates[slot]);"),
    ("PC403", WRITER + "snapshot_cells.cpp", "value(snapshot.new_memory[slot]);"),
    ("PC403", WRITER + "snapshot.cpp", "Snapshot_Observations observations{s}; observations.visit<observation_group::expression>(label);"),
])
def test_rejected(rule, path, source):
    issues = list(violations(path, "\n" + source))
    assert issues
    for issue in issues:
        assert issue.startswith(f"{path}:2: {rule} ")
        assert "\nFix: " in issue
    assert not list(violations(path, f'// {source}\n/*{source}*/ R"cpp({source})cpp"'))


@pytest.mark.parametrize(("path", "source"), [
    (TICK, "void advance_resident_cells(){" + STEPS + "}"),
    (TRANSPORT, "void advance_transport(){ exchange_metabolites(p); update_atp(p); update_biosynthesis(p); update_hypoxia(p); }"),
    (POP + "phases.h", "void advance_transport(gpu_resident_cells&, real, bool);"),
    (STATE, "struct resident_view { real /* same */ *pressure{}; real read() {return pressure[0];} };"),
    (OWNERS, "struct chemistry_state { resident_memory memory; }; using chemistry_owners = state_members<chemistry_state, &chemistry_state::memory>;"),
    (POP + "storage/column_setup.h", "view.chemistry.persistent.chromatin.allocate(columns, n, loci, width);"),
    (POP + "lifecycle/removal/relocate.h", "view.chemistry.persistent.chromatin.relocate(from, to);"),
    (POP + "output/restart/checkpoint.cpp", "owner.checkpoint(stream, n);"),
    (WRITER + "observations.h", 'visit("hypoxia_memory", "none", read);'),
    (WRITER + "snapshot.cpp", 'void save_snapshot(){ add("elapsed_time_in_phase", "min", 1); add("elapsed_time_in_phase","min",1); }'),
    (TRANSPORT, 'profile("hypoxia_memory");'),
])
def test_delegation_and_legacy_sites(path, source):
    assert not list(violations(path, source))


def test_copying_a_legacy_exception_is_not_allowed():
    issues = list(violations(STATE, "struct resident_view { real* pressure;\nreal* pressure; };"))
    assert len(issues) == 1
    assert ":2: PC401" in issues[0]


def test_archive_is_generic_even_through_indirect_includes():
    graph = {"io/checkpoint/archive.h": {"io/helper.h": 4}, "io/helper.h": {"simulation/feature.h": 7},
             "simulation/feature.h": {}}
    (error,) = include_errors(graph)
    assert error.startswith("src/core/io/helper.h:7: PC402 ")
    assert "\nFix: " in error


@pytest.mark.parametrize(("scope", "keys", "reason"), [
    ("owner", ["old", "old"], "expanded"),
    ("owner", ["renamed"], "new"),
    ("owner", ["old"], "unused"),
    ("*", ["old"], "wildcard"),
    ("owner", ["*"], "wildcard"),
])
def test_legacy_policy(scope, keys, reason):
    old = check_state.ledger({"PC401": {"owner": ["old"]}})
    current = {"PC401": {scope: keys}}
    (error,) = check_state.baseline_errors(current, old if reason == "unused" else Counter(), old)
    assert error.startswith(f"scripts/architecture_legacy.json:{3 + len(keys)}: PC601 ")
    assert reason in error
    assert "\nFix: " in error


def test_removing_a_legacy_site_and_exception_together():
    old = check_state.ledger({"PC403": {"writer": ["add(a)", "add(b)"]}})
    assert not list(check_state.baseline_errors({"PC403": {"writer": ["add(b)"]}}, Counter(), old))


def test_wiring_follows_registered_owners(tmp_path):
    root = tmp_path / "src/core/simulation"
    files = {
        "intracellular/state/owners.h": "using chemistry_owners = state_members<chemistry_state, &chemistry_state::mark>;",
        "intracellular/state/resident.h": "persistent.mark.seed(); persistent.mark.divide(); persistent.mark.checkpoint();",
        "population/phenotype/cycle/type_change.h": "view.chemistry.persistent.mark.change_type();",
        "population/output/restart/checkpoint.cpp": "state.persistent.mark.check_format();",
        "population/output/capture/snapshot.cpp": "chemistry.persistent.mark.capture();",
        "population/storage/column_setup.h": "view.chemistry.persistent.mark.allocate();",
    }
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    (issue,) = check_state.check_wiring(tmp_path)
    assert "resident.h:1: PC402" in issue and "mark.relocate" in issue and "\nFix: " in issue
    resident = root / "intracellular/state/resident.h"
    resident.write_text(resident.read_text() + "\npersistent.mark.relocate();")
    assert not list(check_state.check_wiring(tmp_path))
    resident.write_text(resident.read_text() + "\npersistent.mark.relocate();")
    (issue,) = check_state.check_wiring(tmp_path)
    assert "resident.h:3: PC402" in issue
    resident.write_text(files["intracellular/state/resident.h"] + " persistent.mark.relocate();")
    setup = root / "population/storage/column_setup.h"
    bind = "view.chemistry.persistent.mark = mark_binding<>::bind(program.mark, p.mark, columns, slots);"
    setup.write_text(bind)
    assert not list(check_state.check_wiring(tmp_path))
    setup.write_text(bind + files["population/storage/column_setup.h"])
    issue, = check_state.check_wiring(tmp_path)
    assert "column_setup.h:1: PC402" in issue


def test_duplicate_snapshot_operation_fails_at_the_added_copy():
    source = 'void save_snapshot(){\n' + 'add("elapsed_time_in_phase", "min", 1);\n' * 3 + '}'
    (issue,) = violations(WRITER + "snapshot.cpp", source)
    assert "snapshot.cpp:4: PC403" in issue


def test_new_system_owner_and_all_shared_transitions(tmp_path):
    owners = []
    source = "struct resident_view {\n resident_immune immune{}; };"
    assert not list(violations(STATE, source, owners=owners))
    assert owners == [(2, "resident_immune", "immune")]
    snapshot = "struct resident_snapshot { resident_immune_snapshot immune; };"
    assert not list(violations(POP + "snapshot.h", snapshot, owners=owners))
    operations = {
        "storage/column_setup.h": "allocate",
        "storage/columns.h": "seed",
        "lifecycle/division/daughter.h": "inherit",
        "lifecycle/removal/relocate.h": "relocate",
        "phenotype/cycle/type_change.h": "change_type",
        "output/restart/checkpoint.cpp": "checkpoint",
        "output/capture/snapshot.cpp": "capture",
    }
    for file, operation in operations.items():
        path = tmp_path / POP / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"view.immune.{operation}();")
    assert not list(check_state.check_wiring(tmp_path, ["immune"]))
    for file in operations:
        path = tmp_path / POP / file
        call = path.read_text()
        for source, line in [("// " + call, 1), (call + "\n" + call, 2)]:
            path.write_text(source)
            issue, = check_state.check_wiring(tmp_path, ["immune"])
            assert f"{file}:{line}: PC402" in issue and "immune." in issue and "\nFix:" in issue
        path.write_text(call)
    duplicate = tmp_path / POP / "lifecycle/seeding/initialize.cpp"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text("view.immune.seed();")
    issue, = check_state.check_wiring(tmp_path, ["immune"])
    assert "initialize.cpp:1: PC402" in issue


def test_snapshot_visits_follow_registered_groups():
    writer = WRITER + "snapshot_cells.cpp"
    groups = ["immune", "ecm"]
    visits = [f"observations.visit<observation_group::{group}>(emit);" for group in groups]
    assert not list(violations(writer, "".join(visits), groups=groups))
    for source in ["", visits[0], "".join(reversed(visits)), "label(name, units, read);", "row.value(x);"]:
        assert any("PC403" in error for error in violations(writer, source, groups=groups))


def test_owners_need_both_a_header_and_a_live_member(tmp_path):
    view = tmp_path / STATE
    view.parent.mkdir(parents=True)
    view.write_text("struct resident_view { resident_signals signals; };")
    owners = [(1, "resident_signals", "signals")]
    issue, = check_state.owner_headers(tmp_path, owners)
    assert "state.h:1: PC401" in issue and "resident_signals" in issue
    header = tmp_path / "src/core/simulation/signaling/state/signals.h"
    header.parent.mkdir(parents=True)
    header.write_text("// independent state\nstruct resident_signals { real* history; };")
    assert not list(check_state.owner_headers(tmp_path, owners))
    view.write_text("// resident_signals signals;")
    issue, = check_state.owner_headers(tmp_path, [])
    assert "signals.h:2: PC401" in issue and "Fix:" in issue


def test_only_the_registered_writer_can_forward_snapshot_columns():
    source = "Snapshot_Observations observations{s}; value(read(slot));"
    assert not list(violations(WRITER + "snapshot_cells.cpp", source, groups=[]))
    for statement in ["value(read(slot));", "labels.push_back(label);", "output.add(name, units);"]:
        issue, = violations(WRITER + "snapshot_cells.cpp", source + "\n" + statement, groups=[])
        assert "snapshot_cells.cpp:2: PC403" in issue
