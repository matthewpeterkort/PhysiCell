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
    ("PC402", POP + "storage/column_setup.h", "view.chemistry.persistent.chromatin.allocate(columns, n, loci, width);"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "view.chemistry.persistent.chromatin.relocate(from, to);"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "view.memory[to] = view.memory[from];"),
    ("PC402", POP + "lifecycle/division/daughter.h", "view.chemistry.chromatin.states[to * width] = x;"),
    ("PC402", POP + "phenotype/cycle/type_change.h", "view.chemistry.persistent.chromatin.row(i)[j] = x;"),
    ("PC402", POP + "output/restart/checkpoint.cpp", "stream.column(view.new_memory, n);"),
    ("PC402", POP + "output/restart/checkpoint.cpp", "stream.tagged_column(tag, label, view.memory, n);"),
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
        "intracellular/state/owners.h": """
            struct resident_mark {
                static constexpr bool changes_type = true;
                static constexpr bool retains_genome = true;
            };
            struct chemistry_state { resident_mark mark; };
            using chemistry_owners = state_members<chemistry_state, &chemistry_state::mark>;""",
        "intracellular/state/resident.h": "\n".join(
            f"void {op}() const {{ persistent.mark.{op}(); }}"
            for op in ("seed", "divide", "relocate", "retain_genome", "checkpoint")),
        "population/phenotype/cycle/type_change.h": "void resident_change_type(){view.chemistry.persistent.mark.change_type();}",
        "population/output/restart/checkpoint.cpp": "void chemistry(){state.persistent.mark.check_format();}",
        "population/output/capture/snapshot.cpp": "void capture_resident_cells(){chemistry.persistent.mark.capture();}",
        "population/storage/column_setup.h": """
            void prepare_columns(){
                static_assert(ColumnBinding<mark_binding, column_storage, cell_slot>);
                view.chemistry.persistent.mark = mark_binding::bind(required, columns, slots);
            }""",
    }
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    assert not list(check_state.check_wiring(tmp_path))
    inventory = check_state.discover(tmp_path)
    for forbidden in ("using storage_type = empty;", "void bind(){ upload_table(b, profiles); }"):
        inventory[0]["mark_binding"] = forbidden
        issue, = check_state.check_wiring(tmp_path, discovered=inventory)
        assert "PC401" in issue
    for file in list(files)[1:]:
        path = root / file
        source = files[file]
        for changed in ("", source + source, source.replace("void ", "void wrong_")):
            path.write_text(changed)
            assert any("PC402" in issue for issue in check_state.check_wiring(tmp_path))
        path.write_text(source)
    resident = root / "intracellular/state/resident.h"
    resident.write_text(resident.read_text().replace("persistent.mark.retain_genome();", ""))
    issue, = check_state.check_wiring(tmp_path)
    assert "mark.retain_genome" in issue


def test_snapshot_relationships_precede_legacy_exemptions(tmp_path):
    view = tmp_path / STATE
    view.parent.mkdir(parents=True)
    view.write_text("struct resident_view { resident_immune_view immune; };")
    header = tmp_path / OWNERS
    header.parent.mkdir(parents=True)
    header.write_text("""
        struct immune_record {};
        struct captured_history {};
        struct resident_immune_view { using snapshot_type = immune_record; };
        struct resident_history { using snapshot_type = captured_history; };
        struct chemistry_state { resident_history history; };
        using chemistry_owners = state_members<chemistry_state, &chemistry_state::history>;
    """)
    records, members, chemistry = check_state.discover(tmp_path)
    old = check_state.ledger({"PC401": {"simulation/population/state.h BioFVM::resident_view":
                                        ["resident_immune_view immune"]}})
    assert not list(violations(STATE, view.read_text(), old))
    allowed = set(check_state.captures(records, members | chemistry))
    assert allowed == {"immune_record immune", "captured_history history"}

    def errors(field):
        source = f"struct resident_snapshot {{ {field}; }};"
        return list(violations(POP + "snapshot.h", source, owners=[], snapshots=allowed))

    for key in allowed:
        assert not errors(key)
    for key in ("immune_record history", "captured_history orphan", "resident_history_snapshot history"):
        assert "PC401" in errors(key)[0]
    records["resident_snapshot"] = "immune_record immune; captured_history history;"
    assert not list(check_state.snapshot_errors(records, allowed))
    for change in ({"resident_snapshot": "immune_record immune;"}, {"resident_orphan_snapshot": ""}):
        assert any("PC401" in error for error in check_state.snapshot_errors(records | change, allowed))
    del records["captured_history"]
    issue, = check_state.snapshot_errors(records, allowed)
    assert "PC401" in issue and "definition of captured_history" in issue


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
    assert not list(violations(POP + "snapshot.h", snapshot, owners=owners,
                               snapshots={"resident_immune_snapshot immune"}))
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
        name = check_state.FUNCTIONS["population/" + file]
        path.write_text(f"void {name}(){{ view.immune.{operation}(); }}")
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
    assert not list(violations(writer, "void write_cell_snapshot_column(){" + "".join(visits) + "}", groups=groups))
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


@pytest.mark.parametrize("statement", [
    "auto bypass = value;", "value(read(slot));", "labels.push_back(label);", "output.add(name, units);",
    "output[index++] = datum;", "std::copy_n(values, count, output.data());",
    "buffer_array(snapshot.orientation(slot), 3);", "buffer_array(entry.data(), entry.size());",
    "buffer_array(snapshot.custom_values.data(), width);", "Row_Buffer other{output, labels, index};",
    "observations.visit<observation_group::custom>(other);",
])
def test_only_the_registered_writer_can_forward_snapshot_columns(statement):
    source = "void write_cell_snapshot_column(){\n" + statement + "}"
    issues = list(violations(WRITER + "snapshot_cells.cpp", source))
    assert any("snapshot_cells.cpp:2: PC403" in issue for issue in issues)


@pytest.mark.parametrize(("stage", "calls"), [
    ("base", {"seed_resident_row": "seed"}),
    ("attachment", {"seed_resident_row": "seed", "apply_measurements": "measure"}),
    ("placement", {"resident_load_cells": "place", "resident_generate_cells": "place",
                   "seed_insertions": "place", "apply_measurements": "measure"}),
])
def test_placement_calls_are_checked_in_each_producer(tmp_path, stage, calls):
    path = tmp_path / POP / "lifecycle/seeding/initialize.cpp"
    path.parent.mkdir(parents=True)
    source = "".join(f"void {fn}() {{ view.feature.{op}(); }}\n" for fn, op in calls.items())
    path.write_text(source)
    assert not list(check_state.plate_stages(tmp_path, "feature", stage))
    for fn, op in calls.items():
        for broken in (source.replace(fn, "wrong"), source + f"void {fn}() {{ view.feature.{op}(); }}"):
            path.write_text(broken)
            assert any(f"feature.{op}" in issue for issue in check_state.plate_stages(tmp_path, "feature", stage))


def test_observed_workspace_requires_matching_name_reservation_and_capture():
    records = {"gpu_resident_cells": "surface_workspace surface;",
               "surface_workspace": "using snapshot_type = observation; void reserve(); void apply();"}
    assert dict(check_state.observed_workspaces(records)) == {"surface": "surface_workspace"}
    for change in ({"gpu_resident_cells": "surface_workspace data;"},
                   {"surface_workspace": "void reserve(); void apply();"},
                   {"surface_workspace": "using snapshot_type = observation; void reserve();"},
                   {"surface_workspace": "using snapshot_type = observation;"}):
        assert not dict(check_state.observed_workspaces(records | change))
