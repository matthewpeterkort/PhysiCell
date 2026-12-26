#pragma once
#include "index.h"
namespace audit
{
inline const Files functions{{setup, "prepare_columns"},        {contacts, "resident_absorb"},
                             {seed, "resident_seed_columns"},   {division, "resident_divide_cell"},
                             {move_tail, "resident_move_tail"}, {change, "resident_change_type"},
                             {restart, "checkpoint_columns"},   {capture, "capture_resident_cells"}};
inline const Files chemistry_sites{{"seed", resident},          {"divide", resident},     {"relocate", resident},
                                   {"retain_genome", resident}, {"checkpoint", resident}, {"change_type", change},
                                   {"check_format", restart},   {"capture", capture},     {"bind", setup}};
inline const Files operations{{"reaction_tables.type_profiles", "profiles"},
                              {"reaction_tables.species_at", "pool"},
                              {"pools.internal", "internal"},
                              {"mitosis.target", "round_parameters"},
                              {"mitosis.enter", "enter_phase"},
                              {"replication.enter", "enter_phase"},
                              {"checkpoints.reset", "reset_checkpoint"},
                              {"replication.stop", "stop_cycle"},
                              {"checkpoints.stop", "stop_cycle"},
                              {"replication_forks.renew", "divide"},
                              {"replication_forks.unload", "divide"},
                              {"replication_forks.reverse_partition", "divide"},
                              {"replication.checkpoint_error", "checkpoint"},
                              {"removal_ledger.inventory", "record_removal"}};
inline const Words segments{"execution.checkpoint",
                            "cells.checkpoint",
                            "kinematics.checkpoint_locations",
                            "volume.checkpoint_components",
                            "cycle.checkpoint",
                            "kinematics.checkpoint_motion",
                            "cell_damage.checkpoint",
                            "volume.checkpoint_targets",
                            "kinematics.checkpoint_speed",
                            "volume.checkpoint_geometry",
                            "secretion.checkpoint",
                            "rates.checkpoint",
                            "spatial.checkpoint"};
inline const std::map<string, Words> phases{
    {tick,
     {"advance_plate", "advance_transport", "advance_intracellular_chemistry", "advance_phenotype",
      "advance_mechanics"}},
    {transport, {"exchange_metabolites", "update_atp", "update_biosynthesis", "update_hypoxia"}}};
inline string scheduler(const string& path)
{
    return path == tick ? "advance_resident_cells" : "advance_transport";
}
struct Lifecycle
{
    Report& report;
    const Index& index;
    void fail(const string& path, string reason, int line = 1, string rule = "PC402") const
    {
        report.add("src/core/" + path, line, rule, reason,
                   "Call the owner once in the designated lifecycle function and preserve phase order.");
    }
    void calls(const string& path, const string& member, const string& operation, Words expected,
               bool persistent = false) const
    {
        Words actual;
        int line = 1;
        for (auto& c : index.unit(path).calls)
        {
            if (c.member != member || (persistent && !c.persistent))
                continue;
            if (c.operation == operation || (operation == "divide|inherit" && one(c.operation, {"divide", "inherit"})))
            {
                actual.push_back(c.function);
                line = c.line;
            }
        }
        if (!std::is_permutation(actual.begin(), actual.end(), expected.begin(), expected.end()))
        {
            string scope;
            for (auto& fn : expected)
                scope += " " + fn;
            fail(path,
                 "expected " + to_string(expected.size()) + " calls to " + member + "." + operation + " in" + scope +
                     ", found " + to_string(actual.size()),
                 line);
        }
    }
    void expect(const string& path, const string& member, const string& op, bool required = true, string fn = "",
                bool persistent = false) const
    {
        if (fn.empty())
            fn = functions.contains(path) ? functions.at(path) : op;
        calls(path, member, op, required ? Words{fn} : Words{}, persistent);
    }
    void order(const string& path, const string& fn, const Words& expected, const Names& tracked = {},
               bool phase = false) const
    {
        Words actual;
        for (auto& c : index.unit(path).calls)
        {
            if (c.function != fn)
                continue;
            if (expected == segments)
            {
                if (c.operation.starts_with("checkpoint") &&
                    std::ranges::any_of(segments, [&](auto& s) { return s.starts_with(c.member + "."); }))
                    actual.push_back(c.member + "." + c.operation);
            }
            else if (tracked.contains(c.operation) || std::ranges::find(expected, c.operation) != expected.end())
                actual.push_back(c.operation);
        }
        if (actual != expected)
        {
            string reason = "expected in " + fn;
            for (auto& op : expected)
                reason += " " + op;
            fail(path, reason, 1, phase ? "PC203" : "PC402");
        }
    }
    void removal() const
    {
        Names tracked{"resident_remove_linked",  "resident_fill_vacancy", "resident_disconnect", "remove_from_bin",
                      "resident_relocate_edges", "resident_move_tail",    "relocate_bin"};
        order(commit, "resident_commit_population", {"resident_remove_linked"}, tracked);
        order(commit, "resident_fill_vacancies", {"resident_fill_vacancy"}, tracked);
        order(
            move_tail, "resident_remove_linked",
            {"resident_disconnect", "remove_from_bin", "resident_relocate_edges", "resident_move_tail", "relocate_bin"},
            tracked);
        order(move_tail, "resident_fill_vacancy", {"resident_move_tail"}, tracked);
    }
    void plate(const string& member, const string& stage) const
    {
        bool place = stage == "plate_initialization::placement";
        expect(init, member, "seed", !place, "seed_resident_row");
        expect(init, member, "measure", stage != "plate_initialization::base", "apply_measurements");
        calls(init, member, "place",
              place ? Words{"resident_load_cells", "resident_generate_cells", "seed_insertions"} : Words{});
        expect(seed, member, "seed", false);
    }
    void relationship(const string& name, const Record& body) const
    {
        expect(links, name, "disconnect", true, "resident_disconnect");
        expect(links, name, "relocate", true, "resident_relocate_edges");
        for (auto& path : {commit, move_tail})
            for (auto op : {"disconnect", "relocate"})
                expect(path, name, op, false);
        if (body.value("rebuild_index") == "true")
        {
            expect(restart, name, "clear_index", true, "checkpoint_resident_cells");
            expect(restart, "graph", "reconstruct", true, "rebuild_attack_index");
            order(restart, "checkpoint_resident_cells", {"rebuild_attack_index"});
        }
        else if (body.value("rebuild_index") != "false")
            fail(links, "declare " + name + ".rebuild_index");
    }
    string contract(const string& name) const
    {
        return index.contracts.contains(name + "_binding") ? index.contracts.at(name + "_binding") : "";
    }
    void chemical(const string& name, const string& kind) const
    {
        auto& body = index.record(kind);
        auto binding = contract(name);
        bool table = kind == "resident_reaction_tables", ledger = kind == "resident_removal_ledger";
        if (table || ledger)
        {
            if (binding != (table ? "ParameterBinding" : "AccountingBinding"))
                fail(setup, "verify binding for " + name);
        }
        else
        {
            for (string flag : {"changes_type", "retains_genome"})
                if (!one(body.value(flag), {"true", "false"}))
                    fail(chem + "owners.h", "declare " + name + "." + flag);
            if (!one(binding, {"PersistentBinding", "ColumnBinding"}))
                fail(setup, "verify binding for " + name);
            if (binding == "ColumnBinding")
            {
                auto& binder = index.record(name + "_binding");
                if (has(binder.body, "storage_type") || has(binder.body, "program_type") ||
                    has(binder.body, "upload") || has(index.record("gpu_resident_cells").body, name + "_storage"))
                    fail(setup, "duplicate parameter storage for " + name, 1, "PC401");
            }
        }
        for (auto& [op, path] : chemistry_sites)
        {
            bool required = (!table && !ledger) || op == "bind" || (ledger && one(op, {"checkpoint", "capture"}));
            if ((op == "check_format" && body.value("tagged_format") == "false") ||
                (op == "change_type" && body.value("changes_type") == "false") ||
                (op == "retain_genome" && body.value("retains_genome") == "false"))
                required = false;
            expect(path, name, op, required, op == "check_format" ? "chemistry" : "", true);
        }
        for (auto& [key, fn] : operations)
            if (key.starts_with(name + "."))
                expect(resident, name, key.substr(name.size() + 1), true, fn, true);
        if (kind == "resident_mitosis")
            expect(division, "volume", "finish_division");
    }
    void core(const string& name, const string& expression) const
    {
        auto& t = index.unit(pop + "setup.cpp");
        int count = 0;
        for (auto& [i, fn] : t.functions)
            if (fn == "initialize_columns")
                for (int j = i; j < t.end(i); ++j)
                    if (t.at(j, {".", name, "="}) && t.join(j + 3, j + 13).starts_with(expression))
                        ++count;
        if (count != 1)
            fail(pop + "setup.cpp", "verify mandatory binding for " + name, 1, "PC401");
        if (name != "runtime")
            expect(restart, name, "checkpoint");
        if (name == "cells" || name == "cycle")
        {
            expect(division, name, name == "cells" ? "inherit" : "copy");
            expect(move_tail, name, name == "cells" ? "relocate" : "copy");
        }
        if (name == "cells")
            expect(init, name, "seed", true, "seed_resident_row");
        if (name == "cycle")
        {
            expect(seed, name, "seed");
            expect(change, name, "change_type");
        }
        if (name == "spatial")
            expect(init, name, "generate", true, "resident_generate_cells");
    }
    void owner(const string& name, const string& kind) const
    {
        static const Files mandatory{{"resident_cell_rows", "cells"},
                                     {"resident_cycle", "cycle"},
                                     {"resident_spatial_membership", "spatial"},
                                     {"resident_runtime", "runtime"}};
        static const Files expressions{{"cells", "resident_cell_rows(cells)"},
                                       {"cycle", "p.cycle.bind("},
                                       {"spatial", "p.spatial.bind("},
                                       {"runtime", "p.execution.control.bind("}};
        if (mandatory.contains(kind))
        {
            if (mandatory.at(kind) != name)
                fail(setup, "wrong member for " + kind, 1, "PC401");
            else
                core(name, expressions.at(name));
            return;
        }
        if (kind == "resident_chemistry")
        {
            if (index.chemistry.empty() || !has(index.record(kind).body, "chemistry_statepersistent"))
                fail(resident, "missing chemistry inventory", 1, "PC401");
            expect(seed, name, "seed");
            expect(division, name, "divide");
            expect(move_tail, name, "relocate");
            return;
        }
        auto binding = contract(name);
        bool bound =
            index.records.contains(name + "_binding") || index.aliases.contains(name + "_binding") || !binding.empty();
        expect(setup, name, bound ? "bind" : "allocate");
        if (binding == "ParameterBinding")
            return;
        if (bound && !index.verified(name + "_binding", "bind"))
            fail(setup, "verify binding for " + name, 1, "PC401");
        auto& body = index.record(kind);
        bool changes = body.value("changes_type") != "false";
        auto stage = body.value("initialization");
        if (!stage.empty())
        {
            if (binding != "ColumnBinding" || !one(body.value("changes_type"), {"true", "false"}))
                fail(setup, "verify plate binding and changes_type for " + name);
            plate(name, stage);
        }
        else
        {
            expect(seed, name, "seed");
            expect(init, name, "seed", false);
        }
        if (has(body.body, "voidingest("))
            expect(contacts, name, "ingest");
        if (binding == "RelationshipBinding")
        {
            relationship(name, body);
            changes = false;
        }
        else
            expect(move_tail, name, name == "rates" ? "copy" : "relocate");
        expect(change, name,
               name == "rates"                                         ? "seed"
               : stage == "plate_initialization::placement" && changes ? "adjust"
                                                                       : "change_type",
               changes);
        if (name == "attachment_limits")
            expect(pop + "state.h", name, "base", true, "attachment_limit");
        else if (name == "cell_damage")
            expect(pop + "phenotype/input.h", name, "value", true, "resident_phenotype_input");
        else
            expect(capture, name, "capture", true,
                   one(name, {"volume", "kinematics", "rates"}) ? "resident_read_cells" : "");
        if (one(name, {"volume", "kinematics"}))
        {
            if (binding != (name == "volume" ? "PlacementBinding" : "PersistentBinding"))
                fail(setup, "verify binding for " + name, 1, "PC401");
            for (auto& op : segments)
                if (op.starts_with(name + "."))
                    expect(restart, name, op.substr(name.size() + 1));
            expect(division, name, "inherit");
            if (name == "volume")
            {
                expect(division, name, "partition");
                order(restart, "checkpoint_columns", segments);
            }
            else
            {
                expect(division, name, "birth");
                expect(division, name, "separate");
            }
        }
        else
        {
            expect(division, name, name == "rates" ? "copy" : "divide|inherit");
            expect(restart, name, "checkpoint");
        }
    }
    void check() const
    {
        for (auto& [path, expected] : phases)
            order(path, scheduler(path), expected, {}, true);
        removal();
        for (auto& [name, kind] : index.chemistry)
            chemical(name, kind);
        for (auto& [name, kind] : index.members)
            owner(name, kind);
        if (index.records.contains("history_storage"))
        {
            if (!index.verified("history_binding", "bind"))
                fail(setup, "verify history binding", 1, "PC401");
            expect(mech + "advance.cpp", "history", "begin", true, "advance_mechanics");
            for (auto op : {"checkpoint", "checkpoint_rows"})
                expect(restart, "history", op, true, "checkpoint_resident_cells");
            expect(capture, "history", "capture");
        }
    }
};
} // namespace audit
