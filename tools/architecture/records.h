#pragma once
#include "index.h"
namespace audit
{
inline bool host_field(const Index& a, const Field& f)
{
    auto& [type, name, suffix, line] = f;
    if (!suffix.empty())
        return false;
    if (type == "bool")
        return true;
    auto kind = type.ends_with("<>") ? type.substr(0, type.size() - 2) : type;
    auto& body = a.record(kind);
    if (body.path.empty() || body.path == pop + "state.h")
        return type == "resident_view" && name == "view" && !body.path.empty();
    if (type == "projection_range")
        return name == "projection" && body.contains({"voidpublish(", "voidinvalidate(", "voidvalidate("});
    if (type == "population_execution")
        return name == "execution" && body.contains({"column_storagecolumns", "population_control_storagecontrol",
                                                     "voidschedule(", "voidcheckpoint("});
    if (type == "population_clocks")
        return name == "clocks" && body.contains({"voidcheckpoint("});
    if (kind == name + "_workspace")
        return a.snapshots.contains(name);
    return kind.ends_with("_storage") &&
           (a.members.contains(name) || a.chemistry.contains(name) || a.verified(kind, "drain") ||
            a.verified(kind, "reset") ||
            (kind == "history_storage" && name == "history" && a.verified(kind, "checkpoint")));
}
inline bool packed(const Index& a, const string& kind, const Field& f, const string& source)
{
    auto& [type, name, suffix, line] = f;
    if (a.members.contains(name) && a.verified(name + "_binding", "bind") && a.records.contains(type) && suffix.empty())
    {
        auto& owner = a.record(a.members.at(name));
        if (kind == "resident_seed")
            return owner.value("seed_type") == type;
        if (kind == "resident_cell_state")
            return owner.value("packed_type") == type;
        if (kind == "resident_cell")
            return owner.value("capture_type") == type || owner.value("seed_type") == type;
    }
    string role = kind == "resident_seed"         ? "seed"
                  : kind == "resident_cell_state" ? "live"
                  : kind == "resident_cell"       ? "capture"
                                                  : "attributes";
    if (!has(source, "static_assert(PackedRow<" + kind + ",packed_role::" + role + ",") ||
        a.record(kind).value("role") != "packed_role::" + role)
        return false;
    if (role == "attributes")
    {
        if (type == "bool" || name == "bool")
            return suffix == ":1" &&
                   one(name, {"bool", "active", "movable", "outside", "divide", "remove", "attack_stop_pending"});
        return suffix.empty() && one(type + " " + name, {"gpu_cell_id id", "unsignedint phase",
                                                         "resident_type_index type", "std::int8_t death"});
    }
    if (role != "live" && type == "real" && name == "death_rates" && suffix == "[resident_death_models]")
        return true;
    if (!suffix.empty())
        return false;
    if (role == "seed")
        return one(type + " " + name, {"resident_profile_ids profiles", "resident_cell_state state"});
    return (type == "real" && name == "elapsed") ||
           (role == "capture" &&
            one(type + " " + name, {"gpu_phenotype_input phenotype", "unsignedint substrate_profile"}));
}
inline void records(Report& r, const Index& a)
{
    auto fail = [&](const string& path, int line, const string& reason)
    {
        r.add("src/core/" + path, line, "PC401", reason,
              "Define a separate owner, bind its view by value and register its snapshot and lifecycle.");
    };
    for (auto& [kind, body] : a.records)
    {
        auto& path = body.path;
        if (kind != "resident_snapshot" && kind.starts_with("resident_") && kind.ends_with("_snapshot") &&
            !std::ranges::any_of(a.snapshots, [&](auto& s) { return s.second == kind; }))
            fail(path, body.line, "orphaned snapshot " + kind);
        if (kind.starts_with("resident_") && has(path, "/state/") &&
            !std::ranges::any_of(a.members, [&](auto& s) { return s.second == kind; }) &&
            !std::ranges::any_of(a.chemistry, [&](auto& s) { return s.second == kind; }) &&
            !std::ranges::any_of(a.snapshots, [&](auto& s) { return s.second == kind; }))
            fail(path, body.line, "no resident member for " + kind);
        if (!one(kind, {"resident_view", "gpu_resident_cells", "resident_chemistry", "chemistry_state",
                        "resident_snapshot", "resident_snapshot_row", "resident_snapshot_volume", "resident_cell",
                        "resident_cell_attributes", "resident_seed", "resident_cell_state"}))
            continue;
        if (!body.base.empty() &&
            !(one(kind, {"resident_cell", "resident_cell_state"}) && body.base == ":resident_cell_attributes"))
            fail(path, body.line, "unverified base " + body.base + " of " + kind);
        auto& unit = a.unit(path);
        auto text = unit.join(0, unit.size());
        if (one(kind, {"resident_snapshot_row", "resident_snapshot_volume"}))
        {
            bool row = kind == "resident_snapshot_row";
            Words shape =
                row ? Words{"gpu_cell_id", "real[3]", "real", "real[3]", "real", "real[resident_death_models]",
                            "real",        "real[3]"}
                    : Words{"real", "real", "real"};
            Words actual;
            for (auto& f : body.fields)
                actual.push_back(f.type + f.suffix);
            if (shape != actual ||
                !has(text, "static_assert(SnapshotTransport<" + kind + (row ? ",14,true>);" : ",3,false>);")))
                fail(path, body.line, "unchecked transport layout " + kind);
            continue;
        }
        for (auto& f : body.fields)
        {
            bool good = false;
            if (kind == "gpu_resident_cells")
                good = host_field(a, f);
            else if (kind == "resident_view" || kind == "chemistry_state")
            {
                auto& def = a.record(f.type);
                good = f.type.starts_with("resident_") && f.suffix.empty() && !def.path.empty() &&
                       def.path != pop + "state.h" && (kind != "chemistry_state" || a.registered.contains(f.name));
            }
            else if (kind == "resident_chemistry")
                good = f.type == "chemistry_state" && f.name == "persistent" && f.suffix.empty();
            else if (kind == "resident_snapshot")
                good = a.snapshots.contains(f.name) && a.snapshots.at(f.name) == f.type && f.suffix.empty();
            else
                good = packed(a, kind, f, text);
            if (!good)
                fail(path, f.line, "unverified " + kind + " field " + f.type + " " + f.name + f.suffix);
        }
    }
    for (auto& name : a.registered)
        if (!a.chemistry.contains(name))
            fail(chem + "owners.h", 1, "undefined chemistry owner " + name);
    for (auto& [name, kind] : a.snapshots)
    {
        if (!a.records.contains(kind))
            fail(pop + "snapshot.h", 1, "missing definition of " + kind);
        if (!std::ranges::any_of(a.record("resident_snapshot").fields,
                                 [&](auto& f) { return f.name == name && f.type == kind; }))
            fail(pop + "snapshot.h", 1, "missing capture " + kind + " " + name);
    }
}
} // namespace audit
