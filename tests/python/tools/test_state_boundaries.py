"""Regression cases for publication, resident owners and permanent architecture enforcement."""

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
    ("PC401", STATE, "struct Base { real* raw; }; struct resident_view : public Base {};"),
    ("PC401", STATE, "class gpu_resident_cells final : private Storage<int> {};"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "real* ptr = view.memory; ++ptr[i];"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "auto* ptr = view.memory; *ptr = 1;"),
    ("PC402", POP + "lifecycle/removal/relocate.h", "auto* x = view.memory; x[to] = x[from];"),
    ("PC402", POP + "lifecycle/division/daughter.h", "auto p = v->data; auto q = p; q[i] += 1;"),
    ("PC403", WRITER + "snapshot.cpp", "auto& out = labels; out.emplace_back(name);"),
    ("PC403", WRITER + "snapshot.cpp", "auto* out = &labels; out->push_back(label);"),
    ("PC401", STATE, "struct resident_view { real* pressure; };"),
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
    (POP + "lifecycle/removal/relocate.h", "real* ptr = view.memory; consume(ptr[i] + 1);"),
    (POP + "output/capture/snapshot.cpp", "auto* dst = staging.data(); dst[i] = x;"),
    (TICK, "void advance_resident_cells(){" + STEPS + "}"),
    (TRANSPORT, "void advance_transport(){ exchange_metabolites(p); update_atp(p); update_biosynthesis(p); update_hypoxia(p); }"),
    (POP + "phases.h", "void advance_transport(gpu_resident_cells&, real, bool);"),
    (OWNERS, "struct chemistry_state { resident_memory memory; }; using chemistry_owners = state_members<chemistry_state, &chemistry_state::memory>;"),
    (POP + "output/restart/checkpoint.cpp", "owner.checkpoint(stream, n);"),
    (WRITER + "observations.h", 'visit("hypoxia_memory", "none", read);'),
    (TRANSPORT, 'profile("hypoxia_memory");'),
])
def test_delegation(path, source):
    assert not list(violations(path, source))


def test_every_direct_declaration_fails_without_history():
    issues = list(violations(STATE, "struct gpu_resident_cells { cell_slot projected_count;\ncell_slot projected_count; };"))
    assert len(issues) == 2
    assert ":1: PC401" in issues[0]
    assert ":2: PC401" in issues[1]


def test_archive_is_generic_even_through_indirect_includes():
    graph = {"io/checkpoint/archive.h": {"io/helper.h": 4}, "io/helper.h": {"simulation/feature.h": 7},
             "simulation/feature.h": {}}
    (error,) = include_errors(graph)
    assert error.startswith("src/core/io/helper.h:7: PC402 ")
    assert "\nFix: " in error


@pytest.mark.parametrize("contents", ["", "{}", "invalid", '{"PC401": {}}'])
def test_retired_ledger_cannot_return(tmp_path, contents):
    path = tmp_path / "scripts/architecture_legacy.json"
    path.parent.mkdir()
    assert not list(check_state.retirement_errors(tmp_path))
    path.write_text(contents)
    (issue,) = check_state.retirement_errors(tmp_path)
    assert issue.startswith("scripts/architecture_legacy.json:1: PC601 ")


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


def test_snapshot_relationships_require_defined_records(tmp_path):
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
    assert "PC401" in next(violations(STATE, view.read_text()))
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
    issues = list(violations(WRITER + "snapshot.cpp", source))
    assert len(issues) == 3
    assert "snapshot.cpp:2: PC403" in issues[0]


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


def test_snapshot_requires_one_complete_plan_and_no_independent_bulk_path():
    writer = WRITER + "snapshot_cells.cpp"
    source = """void write_cell_snapshot_column(){
        Snapshot_Observations observations{frame};
        Row_Buffer value{output, index};
        Row_Sink emit{context, value};
        observations.visit(emit);
    }"""
    assert not list(violations(writer, source, require_plan=True))
    for call in ("", "observations.visit(emit); observations.visit(emit);", "other.visit(emit);",
                 "observations.visit(other);", "observations.visit(emit); value.legacy_array(ptr, 3);",
                 "observations.visit(emit); another(emit);"):
        assert any("PC403" in error for error in
                   violations(writer, source.replace("observations.visit(emit);", call), require_plan=True))


def test_packed_scalars_require_verified_role_and_reject_independent_state():
    path = POP + "storage/cycle.h"
    source = """struct resident_cell_state : resident_cell_attributes {
        static constexpr auto role = packed_role::live;
        real elapsed;
    };
    static_assert(PackedRow<resident_cell_state, packed_role::live, 40>);"""
    assert not list(violations(path, source))
    for bad in (source.split("static_assert")[0], source.replace("live", "capture"),
                source.replace("elapsed;", "elapsed; real memory;"),
                source.replace("elapsed;", "elapsed; device_buffer<real> data;")):
        assert "PC401" in next(violations(path, bad))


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


def test_template_binding_requires_matching_owner_and_checked_call(tmp_path):
    setup = tmp_path / POP / "storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    setup.write_text("""void prepare_columns(){
        static_assert(ColumnBinding<memory_binding, column_storage, cell_slot>);
        view.memory = memory_binding::bind(required, columns, slots);
    }""")
    header = setup.with_name("memory.h")
    header.write_text("""
        struct resident_memory {};
        template<class View> struct column_binding { using view_type = View; };
        using memory_binding = column_binding<resident_memory>;
    """)
    records = dict(check_state.definitions(tmp_path))

    def verified():
        return ("column_binding", "bind") in check_state.verified_methods(
            tmp_path, records, {"memory": "resident_memory"})

    assert verified()
    records["memory_binding"] = "column_binding<resident_other>"
    assert not verified()
    records["memory_binding"] = "column_binding<resident_memory>"
    setup.write_text(setup.read_text().replace("view.memory", "view.other"))
    assert not verified()


def test_allocation_requires_a_verified_binding_or_matching_core_layout(tmp_path):
    setup = tmp_path / POP / "storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    setup.write_text("""void prepare_columns(){
        static_assert(PersistentBinding<memory_binding<>, column_storage, cell_slot>);
        view.memory = memory_binding<>::bind(program, storage, columns, slots);
    }""")
    records = {"resident_view": "resident_cell_rows cells;", "resident_cell_rows": "resident_cell_state* rows;",
               "resident_memory": "void checkpoint();",
               "memory_binding": "using view_type = resident_memory;"}
    methods = check_state.verified_methods(tmp_path, records, {"memory": "resident_memory"})
    raw = "columns.template allocate<real>(slots)"
    binder = f"struct memory_binding {{ void bind(){{ view.rows = {raw}; }} }};"
    path = POP + "storage/memory.h"
    assert not list(violations(path, binder, methods=methods))
    for bad in (binder.replace("memory_binding", "other_binding"), binder.replace("bind()", "other()")):
        assert "PC401" in next(violations(path, bad, methods=methods))
    assert "PC401" in next(violations(path, binder))
    for file in ("setup.cpp", "setup/packing.cpp", "storage/column_setup.h", "storage/profiles/setup.h", "other.cpp"):
        for allocation in (raw, "p.columns.allocate<real>(capacity)"):
            assert "PC401" in next(violations(POP + file, f"void initialize_columns(){{auto* raw = {allocation};}}",
                                             methods=methods, records=records))
    core = "void initialize_columns(){auto* cells = p.execution.columns.allocate<resident_cell_state>(plan.capacity);}"
    assert not list(violations(POP + "setup.cpp", core, records=records))
    for bad in (core.replace("cells", "memory"), core.replace("resident_cell_state", "real"),
                core.replace("capacity", "capacity, false, width")):
        assert "PC401" in next(violations(POP + "setup.cpp", bad, records=records))
    assert "PC401" in next(violations(POP + "other.cpp", core, records=records))


@pytest.mark.parametrize("statement", [
    "auto* alias = view.custom_data.values; alias[i] = 3;",
    "view.custom_data.row(slot)[component] *= 2;",
    "view.rule_state.rates_at(slot)[column] = result;",
    "auto* alias = view.rule_state.contacts_at(slot); ++alias[i];",
    "view.lineage.ancestry[i].generation++;",
    "view.lineage[i].generation++;",
    "view.lineage.record(event);",
    "p.lineage_events.events[i] = event;",
    "auto& q = p.lineage_events; q.count++;",
    "p.lineage_events.reserve(n);",
])
def test_private_feature_state_is_not_scheduler_scratch(statement):
    for path in (TICK, POP + "lifecycle/division/daughter.h", "simulation/mechanics/population/contacts/interactions.h"):
        assert "PC402" in next(violations(path, "void phase(){" + statement + "}"))


def test_verified_lineage_operations_are_scoped_to_the_defining_type(tmp_path):
    setup = tmp_path / POP / "storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    setup.write_text("""void prepare_columns(){
        static_assert(PersistentBinding<lineage_binding<>, column_storage, cell_slot>);
        static_assert(HostQueue<lineage_event_storage<>>);
        view.lineage = lineage_binding<>::bind(program, queue, columns, slots);
    }""")
    path = POP + "lifecycle/lineage/events.h"
    records = {"resident_lineage": "void checkpoint();", "lineage_binding": "using view_type = resident_lineage;",
               "lineage_event_storage": "using host_lifetime = population_queue; void reserve(); void drain();"}
    methods = check_state.verified_methods(tmp_path, records, {"lineage": "resident_lineage"})
    for kind, fn, call in (("resident_lineage", "checkpoint", "stream.column(ancestry, rows);"),
                           ("lineage_event_storage", "drain", "download_bytes(result, events, bytes);")):
        source = f"class {kind} {{ void {fn}() {{ {call} }} }};"
        assert not list(violations(path, source, methods=methods))
        qualified = f"void {kind}::{fn}() {{ {call} }}"
        assert not list(violations(path, qualified, methods=methods))
        assert "PC402" in next(violations(path, qualified.replace(kind, "scheduler"), methods=methods))
        for bad in (source.replace(kind, "scheduler"), source.replace(fn, "other"), f"void {fn}(){{{call}}}"):
            assert "PC402" in next(violations(path, bad, methods=methods))
        assert "PC402" in next(violations(path, source))
    assert not list(violations(TICK, "auto drain_lineage_events(){ return p.lineage_events.drain(); }"))
    assert "PC402" in next(violations(TICK, "void drain_lineage_events(){download_bytes(out, events, n);}"))


def test_private_access_follows_the_live_member_name():
    records = {"resident_view": "resident_memory history;", "resident_memory": "using snapshot_type = memory_record;"}
    path = POP + "lifecycle/removal/relocate.h"
    assert not list(violations(path, "view.history.relocate(from, to);", records=records))
    for access in ("auto* p = view.history.rows;", "view.history.at(slot)[i]++;", "view.history[slot].value = 0;"):
        assert "PC402" in next(violations(path, access, records=records))


def test_ingestion_is_delegated_once_inside_absorption(tmp_path):
    path = "mechanics/population/contacts/interactions.h"
    source = tmp_path / "src/core/simulation" / path
    source.parent.mkdir(parents=True)
    call = "view.custom_data.ingest(source, target);"
    for function, body in (("resident_absorb", call), ("other", call), ("resident_absorb", call * 2), ("resident_absorb", "")):
        source.write_text(f"void {function}(){{{body}}}")
        issues = list(check_state.delegations(tmp_path, "custom_data", {path: ("ingest",)}))
        assert bool(issues) == (function != "resident_absorb" or body != call)


@pytest.mark.parametrize(("function", "operation"), [
    ("divide", "replication_forks.renew(from, to, forks, seed, birth)"),
    ("divide", "replication_forks.unload(from, forks, pools)"),
    ("divide", "replication_forks.reverse_partition(forks, seed, birth)"),
    ("checkpoint", "replication.checkpoint_error(stream, count)"),
    ("enter_phase", "mitosis.enter(slot, entry)"),
    ("record_removal", "removal_ledger.inventory(slot, type)"),
    ("stop_cycle", "checkpoints.stop(slot)"),
])
def test_chemistry_operations_are_scoped(function, operation):
    path = "src/core/simulation/intracellular/state/resident.h"
    source = f"void {function}() {{ persistent.{operation}; }}"
    assert not list(violations(path, source))
    assert any("PC402" in issue for issue in violations(path, source.replace(function, "wrong", 1)))


def test_untagged_rows_still_require_archive_payload(tmp_path):
    root = tmp_path / "src/core/simulation"
    files = {
        "intracellular/state/owners.h": """
            struct resident_mark {
                static constexpr bool changes_type = false;
                static constexpr bool retains_genome = false;
                static constexpr bool tagged_format = false;
            };
            struct chemistry_state { resident_mark mark; };
            using chemistry_owners = state_members<chemistry_state, &chemistry_state::mark>;""",
        "intracellular/state/resident.h": "\n".join(
            f"void {op}() const {{ persistent.mark.{op}(); }}" for op in ("seed", "divide", "relocate", "checkpoint")),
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
    resident = root / "intracellular/state/resident.h"
    resident.write_text(resident.read_text().replace("persistent.mark.checkpoint();", ""))
    issue, = check_state.check_wiring(tmp_path)
    assert "mark.checkpoint" in issue


def test_setup_input_and_resident_owner_can_share_a_name():
    path = POP + "setup.cpp"
    setup = "void prepare(const Population_Setup& initial) { if (initial.plate.front().vertical) {} }"
    assert not list(violations(path, setup))
    for bad in (setup.replace("initial.plate", "view.plate"), setup.replace("Population_Setup", "resident_view"),
                setup + "void phase() { initial.plate.front().vertical; }"):
        assert "PC402" in next(violations(path, bad))


def test_relationship_repair_does_not_run_in_ordinary_relocation(tmp_path):
    root = tmp_path / "src/core/simulation"
    links = root / "mechanics/population/springs/links.h"
    links.parent.mkdir(parents=True)
    links.write_text("""
        void resident_disconnect() { view.attacks.disconnect(slot); }
        void resident_relocate_edges() { view.attacks.relocate(from, to); }
    """)
    restart = root / "population/output/restart/checkpoint.cpp"
    restart.parent.mkdir(parents=True)
    restart.write_text("""
        void rebuild_attack_index() { graph.reconstruct(slot, count, exchange); }
        void checkpoint_resident_cells() { view.attacks.clear_index(count, fill); rebuild_attack_index(); }
    """)

    def issues():
        return list(check_state.relationship_calls(tmp_path, "attacks", "static constexpr bool rebuild_index = true;"))

    assert not issues()
    move = root / "population/lifecycle/removal/relocate.h"
    move.parent.mkdir(parents=True)
    move.write_text("void resident_move_tail() { view.attacks.relocate(tail, slot); }")
    issue, = issues()
    assert "expected 0 calls to attacks.relocate" in issue
    move.write_text("")
    restart.write_text(restart.read_text().replace("graph.reconstruct(slot, count, exchange);", ""))
    issue, = issues()
    assert "reconstruction in rebuild_attack_index" in issue


def test_removal_order_requires_separate_independent_path(tmp_path):
    root = tmp_path / POP / "lifecycle"
    (root / "removal").mkdir(parents=True)
    (root / "commit.cpp").write_text("""
        void resident_commit_population() { resident_remove_linked(); }
        void resident_fill_vacancies() { resident_fill_vacancy(); }
    """)
    path = root / "removal/relocate.h"
    source = """
        void resident_remove_linked() {
            resident_disconnect(); view.spatial.remove_from_bin();
            resident_relocate_edges(); resident_move_tail(); view.spatial.relocate_bin();
        }
        void resident_fill_vacancy() { resident_move_tail(); }
    """
    path.write_text(source)
    assert not list(check_state.removal_order(tmp_path))
    for original, replacement in (
        ("resident_relocate_edges(); resident_move_tail();", "resident_move_tail(); resident_relocate_edges();"),
        ("resident_fill_vacancy() {", "resident_fill_vacancy() { resident_disconnect();"),
        ("view.spatial.relocate_bin();", ""),
    ):
        path.write_text(source.replace(original, replacement))
        issue, = check_state.removal_order(tmp_path)
        assert "PC402" in issue


def test_generated_position_must_be_local():
    path = POP + "lifecycle/seeding/initialize.cpp"
    code = "void generate(){gpu_cell_location p{}; p.position[i] = x;}"
    assert not list(violations(path, code))
    for bad in (code.replace("p.position", "view.p.position"),
                code.replace("gpu_cell_location p{};", "auto& p = view.locations[i];"),
                code.replace("p{};", "p;"), code.replace("p{};", "p{}; } void next(){")):
        assert "PC402" in next(violations(path, bad))


def test_checkpoint_segments_have_one_owner_and_fixed_order(tmp_path):
    path = tmp_path / POP / "output/restart/checkpoint.cpp"
    path.parent.mkdir(parents=True)
    calls = [
        "p.execution.checkpoint(stream);",
        "v.cells.checkpoint(stream, count);",
        "v.kinematics.checkpoint_locations(stream, count);",
        "v.volume.checkpoint_components(stream, count);",
        "v.cycle.checkpoint(stream, count);",
        "v.kinematics.checkpoint_motion(stream, count);",
        "v.cell_damage.checkpoint(stream, count);",
        "v.volume.checkpoint_targets(stream, count);",
        "v.kinematics.checkpoint_speed(stream, count);",
        "v.volume.checkpoint_geometry(stream, count);",
        "v.secretion.checkpoint(stream, count, p.secretion, v.substrates.fields());",
        "v.rates.checkpoint(stream, count);",
        "p.spatial.checkpoint(stream, count);",
    ]

    def check(rows):
        path.write_text("void checkpoint_columns(){" + "".join(rows) + "}")
        return list(check_state.checkpoint_order(tmp_path))

    assert not check(calls)
    for bad in (calls[::-1], calls[:-1], calls + calls[-1:], [calls[0].replace("execution", "volume"), *calls[1:]]):
        assert "PC402" in check(bad)[0]


def test_placement_and_packed_records_require_verified_owner(tmp_path):
    setup = tmp_path / POP / "storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    source = """void prepare_columns() {
        static_assert(PlacementBinding<volume_binding, column_storage, cell_slot>);
        view.volume = volume_binding::bind(layout, p.volume, columns, slots);
    }"""
    records = {
        "resident_view": "resident_volume volume;",
        "resident_volume": "using packed_type = volume_state; using capture_type = volume_capture;",
        "volume_binding": "using view_type = resident_volume;",
        "volume_state": "real radius, total_volume;",
        "volume_capture": "real radius;",
    }
    for valid in (True, False):
        setup.write_text(source if valid else source.replace("PlacementBinding", "UnverifiedBinding"))
        methods = check_state.verified_methods(tmp_path, records, {"volume": "resident_volume"})
        for path, record, kind in ((STATE, "resident_cell_state", "volume_state"),
                                   ("simulation/population_records.h", "resident_cell", "volume_capture")):
            decl = f"struct {record} {{ {kind} volume; }};"
            errors = list(violations(path, decl, methods=methods, records=records))
            assert bool(errors) != valid
            assert "PC401" in next(violations(path, decl.replace(" volume;", " other;"),
                                              methods=methods, records=records))


@pytest.mark.parametrize("path", ["output/restart/checkpoint.cpp", "output/capture/snapshot.cpp",
                                  "lifecycle/division/daughter.h"])
def test_checkpoint_columns_are_distinct_from_indexed_domain_reads(path):
    for expression in ("view.rates.column(s)", "view.secretion.column(s)", "table->column(index(x, y))"):
        assert not list(violations(POP + path, f"void read(){{auto value = {expression};}}"))
    for statement in ("stream.column(view.raw);", "archive->column(rows, count);", "writer.column(view.raw, n);"):
        assert "PC402" in next(violations(POP + path, f"void save(){{{statement}}}"))


def test_typed_transfer_is_limited_to_checked_span_extents():
    source = """
        template<class T> void download_span(std::span<T> destination, std::span<const T> source) {
            if (destination.size() != source.size()) throw std::length_error("mismatch");
            if (!destination.empty()) download_bytes(destination.data(), source.data(), destination.size_bytes());
        }
    """
    path = POP + "output/capture/projection.h"
    assert not list(violations(path, source))
    for invalid in (source.replace("source.data()", "view.raw"),
                    source.replace("destination.size_bytes()", "bytes"),
                    source.replace("!=", "=="),
                    source.replace("span<const T>", "span<const double>"),
                    source.replace("if (!destination.empty())", "if (view.enabled())"),
                    source + "void save(){download_bytes(dst, src, bytes);}"):
        assert "PC402" in next(violations(path, invalid))
    assert "PC402" in next(violations(POP + "lifecycle/removal/wash.cpp", source))


def test_optional_table_requirements_do_not_authorize_raw_allocations(tmp_path):
    setup = tmp_path / POP / "storage/column_setup.h"
    setup.parent.mkdir(parents=True)
    setup.write_text("""void prepare_columns(){
        static_assert(PersistentBinding<exchange_binding<>, column_storage, cell_slot>);
        view.exchange = exchange_binding<>::bind(input, storage, columns, slots);
    }""")
    records = {"resident_exchange": "void capture();", "exchange_binding": "using view_type = resident_exchange;"}
    methods = check_state.verified_methods(tmp_path, records, {"exchange": "resident_exchange"})
    statement = "if (input.enabled()) view.rows = columns.allocate<real>(slots);"
    binder = "struct exchange_binding {void bind(){" + statement + "}};"
    assert not list(violations(POP + "storage/exchange.h", binder, methods=methods))
    for source in (binder.replace("exchange_binding", "other_binding"), binder.replace("bind()", "allocate_extra()")):
        assert "PC401" in next(violations(POP + "storage/exchange.h", source, methods=methods))


def test_transport_requires_checked_dimensions_and_value_semantics():
    path = POP + "snapshot_records.h"
    source = """
        struct resident_snapshot_volume { real total, nuclear, fluid; };
        static_assert(SnapshotTransport<resident_snapshot_volume, 3, false>);
    """
    assert not list(violations(path, source))
    for bad in ("fluid[3]", "*fluid", "fluid, memory"):
        assert "PC401" in next(violations(path, source.replace("fluid", bad)))
    assert "PC401" in next(violations(path, source.replace("3, false", "4, false")))


def test_projection_ownership_requires_expiration_and_bounds():
    state = "struct gpu_resident_cells { projection_range projection; };"
    contract = "void publish(size_t); void invalidate(); void validate(size_t, size_t, size_t);"
    assert not list(violations(STATE, state, records={"projection_range": contract}))
    for method in ("publish", "invalidate", "validate"):
        broken = {"projection_range": contract.replace(method, "missing")}
        assert "PC401" in next(violations(STATE, state, records=broken))


def test_host_snapshot_composition_requires_defined_components():
    records, _, _ = check_state.discover(check_state.ROOT)
    components = set(check_state.representation_members(records))
    assert components == {"snapshot_records records", "snapshot_imported imported",
                          "snapshot_field field", "snapshot_projection projection"}
    for component in components:
        kind, member = component.split()
        incomplete = records | {kind: ""}
        allowed = set(check_state.representation_members(incomplete))
        for field in (component, f"{kind} other_{member}"):
            source = f"struct resident_snapshot {{ {field}; }};"
            assert "PC401" in next(violations(POP + "snapshot.h", source, owners=[], snapshots=allowed))
