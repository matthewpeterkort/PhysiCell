#pragma once
#include "source.h"
namespace audit
{
inline const string pop = "simulation/population/", chem = "simulation/intracellular/state/",
                    mech = "simulation/mechanics/population/";
inline const string setup = pop + "storage/column_setup.h", seed = pop + "storage/columns.h",
                    init = pop + "lifecycle/seeding/initialize.cpp", division = pop + "lifecycle/division/daughter.h",
                    move_tail = pop + "lifecycle/removal/relocate.h", change = pop + "phenotype/cycle/type_change.h",
                    restart = pop + "output/restart/checkpoint.cpp", capture = pop + "output/capture/snapshot.cpp",
                    resident = chem + "resident.h", contacts = mech + "contacts/interactions.h",
                    links = mech + "springs/links.h", commit = pop + "lifecycle/commit.cpp",
                    tick = pop + "timestep.cpp", transport = pop + "transport/advance.cpp";
struct Field
{
    string type, name, suffix;
    int line;
};
struct Record
{
    string path, base, body;
    int line{};
    std::vector<Field> fields;
    // Values used by ownership rules are aliases or constant initializers.
    string value(const string& key) const
    {
        auto pos = body.find(key + "=");
        if (pos == string::npos)
            return {};
        pos += key.size() + 1;
        return body.substr(pos, body.find(';', pos) - pos);
    }
    bool contains(std::initializer_list<string> parts) const
    {
        return std::ranges::all_of(parts, [&](auto& part) { return has(body, part); });
    }
};
inline std::vector<Field> declarations(const Tokens& t, int start, int end)
{
    std::vector<Field> result;
    int depth = 0;
    bool method = false, initializer = false;
    string type;
    for (int i = start; i < end; ++i)
    {
        if (one(t[i], {"private", "protected", "public"}) && t[i + 1] == ":")
        {
            start = i + 2;
            ++i;
            continue;
        }
        if (t[i] == "{")
        {
            if (method)
            {
                start = t.end(i) + 1;
                method = false;
            }
            i = std::max(i, t.end(i));
            continue;
        }
        if (t[i] == "(" && !initializer)
            method = true;
        if (t[i] == "=" && t[i - 1] != "operator")
            initializer = true;
        if (t[i] == "<")
            ++depth;
        if (t[i] == ">" && depth)
            --depth;
        if ((t[i] != "," || depth || method) && t[i] != ";")
            continue;
        if (!method && i > start && !one(t[start], {"using", "friend", "static", "typedef"}))
        {
            int k = start;
            while (k < i && !one(t[k], {"=", "{", "[", ":"}))
                ++k;
            auto declarator = type.empty() ? string{} : t.join(start, k - 1);
            if (type.empty())
                type = t.join(start, k - 1);
            int stop = k;
            while (stop < i && !one(t[stop], {"=", "{"}))
                ++stop;
            result.push_back({type + declarator, t[k - 1], t.join(k, stop), t.line(i)});
        }
        if (t[i] == ";")
        {
            type.clear();
            depth = 0;
            method = false;
        }
        initializer = false;
        start = i + 1;
    }
    return result;
}
struct Call
{
    string function, member, operation;
    int line;
    bool persistent;
};
struct Unit : Tokens
{
    std::vector<Call> calls;
    std::map<int, string> functions, classes;
    explicit Unit(const string& src) : Tokens(src)
    {
        auto& t = *this;
        for (int i = 0; i < size(); ++i)
        {
            if (t[i] != "{")
                continue;
            int j = i - 1;
            while (one(t[j], {"const", "noexcept", "override"}))
                --j;
            if (t[j] == ")")
            {
                int name = end(j) - 1;
                if (identifier(t[name]) &&
                    !one(t[name], {"if", "while", "switch", "for", "KOKKOS_LAMBDA", "KOKKOS_CLASS_LAMBDA", "catch"}))
                {
                    functions[i] = t[name];
                    if (t[name - 1] == "::")
                        classes[i] = t[name - 2] == ">" ? t[name - 4] : t[name - 2];
                }
            }
        }
    }
};
struct Index
{
    std::map<string, Unit> units;
    std::map<string, Record> records;
    Files members, chemistry, contracts, aliases, snapshots;
    Names registered, private_names, queues;
    std::set<std::pair<string, string>> methods;
    const Record& record(const string& name) const
    {
        static const Record empty;
        return records.contains(name) ? records.at(name) : empty;
    }
    const Unit& unit(const string& path) const
    {
        static const Unit empty("");
        return units.contains(path) ? units.at(path) : empty;
    }
    bool verified(const string& kind, const string& fn) const
    {
        return methods.contains({kind, fn});
    }
    explicit Index(const Files& files)
    {
        collect_records(files);
        collect_calls();
        verify_bindings();
        collect_snapshots();
    }

  private:
    void collect_records(const Files& files)
    {
        for (auto& [path, src] : files)
        {
            if (!prefix(path, {"simulation/", "io/snapshot/"}))
                continue;
            auto& t = units.try_emplace(path, src).first->second;
            bool simulation = path.starts_with("simulation/");
            if (!simulation)
                continue;
            for (int i = 0; i < t.size(); ++i)
            {
                if (path == chem + "owners.h" && t.at(i, {"using", "chemistry_owners", "=", "state_members", "<"}))
                {
                    for (int j = i + 5; j < t.size() && t[j] != ";"; ++j)
                        if (t.at(j, {"&", "chemistry_state", "::"}))
                            registered.insert(t[j + 3]);
                }
                if (t[i] == "using" && t[i + 1].ends_with("_binding") && t[i + 2] == "=")
                    aliases[t[i + 1]] = t.join(i + 3, t.find(i + 3, ";"));
                if (!one(t[i], {"class", "struct"}) || !identifier(t[i + 1]) || t[i - 1] == "enum")
                    continue;
                int j = i + 2;
                if (t[j] == "final")
                    ++j;
                int base = j;
                if (t[j] == ":")
                    while (j < t.size() && !one(t[j], {";", "{"}))
                        ++j;
                if (t[j] != "{" || t.end(j) <= j)
                    continue;
                t.classes[j] = t[i + 1];
                if (header(fs::path(path).extension().string()))
                    records[t[i + 1]] = {path, t.join(base, j), t.join(j + 1, t.end(j)), t.line(i),
                                         declarations(t, j + 1, t.end(j))};
            }
        }
        for (auto& field : record("resident_view").fields)
            if (field.type.starts_with("resident_") && identifier(field.name))
                members[field.name] = field.type;
        for (auto& field : record("chemistry_state").fields)
            if (registered.contains(field.name))
                chemistry[field.name] = field.type;
    }

    void collect_calls()
    {
        for (auto& [path, t] : units)
        {
            std::vector<string> scopes{""};
            for (int i = 0; i < t.size(); ++i)
            {
                if (t[i] == "{")
                {
                    scopes.push_back(t.functions.contains(i) ? t.functions.at(i) : scopes.back());
                    continue;
                }
                if (t[i] == "}" && scopes.size() > 1)
                {
                    scopes.pop_back();
                    continue;
                }
                auto& fn = scopes.back();
                if (path == setup && fn == "prepare_columns" && t.at(i, {"static_assert", "("}) && t[i + 3] == "<")
                    contracts[t[i + 4]] = t[i + 2];
                if (!identifier(t[i]))
                    continue;
                if (t[i + 1] == "(")
                {
                    string member = access(t[i - 1]) ? t[i - 2] : "";
                    t.calls.push_back({fn, member, t[i], t.line(i), access(t[i - 3]) && t[i - 4] == "persistent"});
                }
                if (access(t[i - 1]) && t.at(i + 1, {"=", t[i] + "_binding"}))
                {
                    int j = i + 3;
                    if (t[j] == "<")
                        j = t.find(j, ">") + 1;
                    if (t.at(j, {"::", "bind", "("}))
                        t.calls.push_back({fn, t[i], "bind", t.line(i), t[i - 2] == "persistent"});
                }
            }
        }
    }

    void verify_bindings()
    {
        for (auto list : {&members, &chemistry})
            for (auto& [name, kind] : *list)
            {
                auto binding = name + "_binding";
                auto& body = record(binding);
                bool assigned = std::ranges::any_of(unit(setup).calls,
                                                    [&](auto& c)
                                                    {
                                                        return c.function == "prepare_columns" && c.member == name &&
                                                               c.operation == "bind" &&
                                                               c.persistent == (list == &chemistry);
                                                    });
                if (!assigned || !contracts.contains(binding))
                    continue;
                if (!one(contracts.at(binding),
                         {"PersistentBinding", "ColumnBinding", "PlacementBinding", "RelationshipBinding"}))
                    continue;
                if (aliases.contains(binding))
                {
                    auto alias = aliases.at(binding);
                    auto generic = alias.substr(0, alias.find('<'));
                    if (!one(alias, {generic + "<" + kind + ">", generic + "<" + kind + "," + name + "_storage>"}) ||
                        record(generic).value("view_type") != "View")
                        continue;
                    methods.emplace(generic, "bind");
                }
                else if (body.value("view_type") != kind)
                    continue;
                methods.emplace(binding, "bind");
                methods.emplace(kind, "capture");
                methods.emplace(kind, "checkpoint");
                if (has(body.body, "view.allocate("))
                    methods.emplace(kind, "allocate");
            }
        for (auto& [kind, contract] : contracts)
        {
            auto& body = record(kind);
            if (contract == "HostQueue" &&
                body.contains({"usinghost_lifetime=population_queue;", "reserve(", "drain("}))
                methods.emplace(kind, "drain");
            if (contract == "HostWorkspace" &&
                body.contains({"usinghost_lifetime=population_workspace;", "reserve(", "reset("}))
                methods.emplace(kind, "reset");
            if (contract == "HistoryBinding" && kind == "history_binding" &&
                body.value("storage_type") == "history_storage<Buffer>")
            {
                auto& t = unit(setup);
                for (auto& [i, fn] : t.functions)
                    if (fn == "prepare_columns")
                    {
                        for (int j = i; j < t.end(i); ++j)
                            if (t.at(j, {"history_binding", "<", ">", "::", "bind", "("}) &&
                                has(t.join(j, t.end(j + 5)), "p.history,"))
                            {
                                methods.emplace(kind, "bind");
                                methods.emplace("history_storage", "checkpoint");
                            }
                    }
            }
        }
    }

    void collect_snapshots()
    {
        for (auto& f : record("gpu_resident_cells").fields)
        {
            string kind = f.type.substr(0, f.type.find('<'));
            if (record(kind).value("host_lifetime") == "population_queue")
            {
                queues.insert(f.name);
                private_names.insert(f.name);
            }
            if (kind == f.name + "_workspace" &&
                record(kind).contains({"voidreserve(", "voidapply(", "usingsnapshot_type="}))
                snapshots[f.name] = record(kind).value("snapshot_type");
        }
        for (auto list : {&members, &chemistry})
            for (auto& [name, kind] : *list)
            {
                auto type = record(kind).value("snapshot_type");
                if (!type.empty())
                {
                    snapshots[name] = type;
                    if (list == &members)
                        private_names.insert(name);
                }
            }
        if (records.contains("history_storage"))
            snapshots["history"] = record("history_storage").value("snapshot_type");
        if (record("snapshot_records")
                .contains({"position_frameframe", "vector<resident_cell>", "vector<gpu_cell_location>"}))
            snapshots["records"] = "snapshot_records";
        if (record("snapshot_imported").contains({"resident_importsrows", "vector<resident_cell>", "cell(", "id("}))
            snapshots["imported"] = "snapshot_imported";
        if (record("snapshot_projection")
                .contains({"vector<resident_snapshot_row>", "vector<resident_snapshot_volume>", "validate(", "prepare(",
                           "reset_selection(", "id("}))
            snapshots["projection"] = "snapshot_projection";
        if (record("snapshot_field").contains({"fluid_snapshot", "extracellular_snapshot", "capture(gpu_field&"}))
            snapshots["field"] = "snapshot_field";
    }
};
} // namespace audit
