#pragma once
#include "lifecycle.h"
namespace audit
{
struct Scope
{
    string fn, kind;
    Names inputs, positions, aliases;
};
inline bool core_allocation(const Index& a, const string& path, const string& fn, const Tokens& t, int i)
{
    int first = i;
    while (first > 0 && !one(t[first - 1], {";", "{", "}", ")", "else"}))
        --first;
    auto call = t.join(first, t.find(i, ";"));
    if (path == pop + "setup.cpp" && fn == "initialize_columns")
    {
        if (call == "auto*cells=p.execution.columns.allocate<resident_cell_state>(plan.capacity)")
            return a.record("resident_view").contains({"resident_cell_rowscells"}) &&
                   a.record("resident_cell_rows").contains({"resident_cell_state*rows"});
        return t.at(first, {"auto", "*"}) &&
               call == "auto*" + t[first + 2] + "=p.execution.columns.allocate<" + t[i + 2] + ">(plan.capacity)" &&
               has(a.record("resident_view").body, t[i + 2] + "*" + t[first + 2]);
    }
    if (path == pop + "storage/cycle.h" && fn == "bind")
        return call == "slot_profiles=columns.templateallocate<resident_profile_ids>(capacity)" &&
               a.record("cycle_profile_rows").contains({"resident_profile_ids*slot_profiles"});
    if (path == pop + "storage/spatial.h" && fn == "reserve")
        return call == "sorted_positions=columns.allocate<spatial_xyz>(capacity)" &&
               a.record("spatial_workspace_storage").contains({"spatial_xyz*sorted_positions"});
    return path == mech + "mechanics_setup.h" && fn == "reserve_mechanics_scratch" &&
           call == "p.spatial." + t[first + 4] + "=p.execution.columns.allocate<" + t[i + 2] + ">(capacity)" &&
           has(a.record("spatial_storage").body, t[i + 2] + "*" + t[first + 4]);
}
inline bool transfer(const Tokens& t, int i)
{
    if (t[i] == "download_bytes")
        return true;
    if (!one(t[i], {"column", "tagged_column"}) || !access(t[i - 1]))
        return false;
    if (one(t[i - 2], {"stream", "archive"}))
        return true;
    for (int j = i + 2; j < t.end(i + 1); ++j)
    {
        if (t[j] == ",")
            return true;
        j = std::max(j, t.end(j));
    }
    return false;
}
inline bool bounded(const Tokens& t, int i)
{
    int open = i;
    while (open > 0 && t[open] != "{")
        --open;
    int start = open;
    while (start > 0 && t[start] != "void")
        --start;
    auto head = t.join(start, i);
    auto guard =
        "voiddownload_span(std::span<T>destination,std::span<constT>source){if(destination.size()!=source.size())throwstd::length_error("s;
    return head.starts_with(guard) && head.ends_with(");if(!destination.empty())") &&
           t.join(i, t.end(open)) == "download_bytes(destination.data(),source.data(),destination.size_bytes());" &&
           std::count(t.words.begin() + open, t.words.begin() + i, ";") == 1;
}
inline bool chemistry_access(const string& path, const string& fn, const string& member, const string& op)
{
    if (chemistry_sites.contains(op))
        return chemistry_sites.at(op) == path;
    if (one(op, {"enabled", "columns"}))
        return one(fn, {"round_parameters", "reset_checkpoint", "record_membrane_loss", "capture_cargo",
                        "prepare_columns", "chemistry"});
    if (path != resident)
        return false;
    auto key = member + "." + op;
    if (key == "removal_ledger.cumulative")
        return one(fn, {"record_membrane_loss", "record_removal"});
    return operations.contains(key) && operations.at(key) == fn;
}
struct Writer
{
    bool rows, writer, added = false;
    string fn, buffer, sink, buffer_type, sink_type;
    explicit Writer(const string& path)
        : rows(path == "io/snapshot/snapshot_cells.cpp"), writer(rows || path == "io/snapshot/snapshot.cpp"),
          fn(rows ? "write_cell_snapshot_column" : "save_snapshot"), buffer(rows ? "value" : "add"),
          sink(rows ? "emit" : "label"), buffer_type(rows ? "Row_Buffer" : "Label_Buffer"),
          sink_type(rows ? "Row_Sink" : "Schema_Sink")
    {
    }
    bool violation(const string& path, const string& function, const Tokens& t, int i, bool alias)
    {
        auto& w = t[i];
        if ((alias || w == "labels") && access(t[i + 1]) &&
            one(t[i + 2], {"push_back", "emplace_back", "insert", "assign", "resize", "clear"}))
        {
            if (added || path != "io/snapshot/observations/sinks.h" || w != "labels" || t[i + 2] != "push_back")
                return true;
            added = true;
        }
        if (one(w, {"observation_plan", "observation_group"}))
            return true;
        if (t[i + 1] == "(" &&
            (one(w, {"buffer_array", "legacy_array", "add", "value"}) || (writer && one(w, {"label", "emit"}))))
            return !(w == "value" && t[i + 2] == ")" && access(t[i - 1]));
        if (!writer)
            return false;
        if (rows && w == "output" && t[i - 1] != ">")
            return function != fn || !t.at(i - 3, {"Row_Buffer", "value", "{"});
        if (one(w, {"Row_Buffer", "Label_Buffer", "Row_Sink", "Schema_Sink"}))
            return function != fn || !(t.at(i, {buffer_type, buffer, "{", rows ? "output" : "labels", ",",
                                                rows ? "index" : "width", "}"}) ||
                                       t.at(i, {sink_type, sink, "{", rows ? "context" : "frame", ",", buffer, "}"}));
        if (w == buffer)
            return t[i - 1] != buffer_type && t[i - 5] != sink_type;
        if (w == sink)
            return t[i - 1] != sink_type && !(t.at(i - 4, {"observations", ".", "visit", "(", sink, ")"}));
        if (w == "visit")
            return function != fn || !t.at(i - 2, {"observations", ".", "visit", "(", sink, ")", ";"});
        return false;
    }
};
inline void sites(Report& r, const Index& a, const string& path, const Unit& t, bool require_plan = true)
{
    bool output = path.starts_with("io/snapshot/");
    if (path == "io/snapshot/observations.h")
        return;
    bool shared = path == resident || prefix(path, {pop + "output/", pop + "lifecycle/"});
    bool life = one(path, {change, division, move_tail, init, pop + "lifecycle/seeding/position.h", seed});
    bool scheduled = shared || life || one(path, {tick, contacts, pop + "setup.cpp"});
    Writer writer(path);
    std::vector<Scope> stack(1);
    for (int i = 0; i < t.size(); ++i)
    {
        auto& w = t[i];
        if (w == "{")
        {
            Scope scope{stack.back().fn, stack.back().kind, {}, {}, {}};
            if (t.functions.contains(i))
            {
                scope.fn = t.functions.at(i);
                int close = i - 1;
                while (close > 0 && t[close] != ")")
                    --close;
                for (int j = t.end(close); j < close; ++j)
                    if (t.at(j, {"Population_Setup", "&"}))
                        scope.inputs.insert(t[j + 2]);
            }
            if (t.classes.contains(i))
                scope.kind = t.classes.at(i);
            stack.push_back(scope);
        }
        if (w == "}" && stack.size() > 1)
            stack.pop_back();
        auto& scope = stack.back();
        auto& fn = scope.fn;
        auto seen = [&](const string& word, Names Scope::* set)
        { return std::ranges::any_of(stack, [&](auto& s) { return (s.*set).contains(word); }); };
        auto issue = [&](string rule, string msg, string fix)
        { r.add("src/core/" + path, t.line(i), rule, msg + " in " + fn, fix); };
        auto direct = [&](string msg) { issue("PC402", msg, "Delegate column operations to the resident owner."); };
        if ((output || scheduled) && identifier(w) && one(t[i + 1], {"=", "{"}))
        {
            int j = i + 2;
            while (one(t[j], {"&", "*", "("}))
                ++j;
            if (seen(t[j], &Scope::aliases) || (output && (t[j] == "labels" || t[j + 2] == "labels")) ||
                (scheduled && access(t[j + 1]) &&
                 (life || one(t[j], {"view", "v", "persistent"}) || a.private_names.contains(t[j + 2]))))
                scope.aliases.insert(w);
        }
        bool alias = (scheduled || output) && !access(t[i - 1]) && seen(w, &Scope::aliases);
        if (output)
        {
            if (writer.violation(path, fn, t, i, alias))
                issue("PC403", "unregistered use of " + w,
                      "Register names, units and values together in observations.h.");
            continue;
        }
        if (t[i + 1] == "(" && !one(t[i - 1], {"void", "transported_population"}))
            for (auto& [file, ops] : phases)
                if (std::ranges::find(ops, w) != ops.end() && (path != file || fn != scheduler(file)))
                    issue("PC203", "misplaced phase " + w, "Call only from " + scheduler(file) + ".");
        if (w == "allocate" && t[i + 1] == "<" && !(one(fn, {"bind", "allocate"}) && a.verified(scope.kind, fn)) &&
            !core_allocation(a, path, fn, t, i))
            issue("PC401", "unverified column allocation", "Allocate through the checked binding for this owner.");
        if (t[i - 2] == "persistent" && access(t[i - 1]) && access(t[i + 1]) &&
            (chemistry_sites.contains(t[i + 2]) || shared || one(path, {change, setup})) &&
            !chemistry_access(path, fn, w, t[i + 2]))
            direct("misplaced " + w + "." + t[i + 2]);
        if (!scheduled)
            continue;
        if (life && w == "gpu_cell_location" && identifier(t[i + 1]) && t.at(i + 2, {"{", "}", ";"}) &&
            one(t[i - 1], {"{", ";", "}"}))
            scope.positions.insert(t[i + 1]);
        if (alias && t[i - 1] == "*" && !identifier(t[i - 2]))
        {
            bool grouped = t[i - 2] == "(" && t[i + 1] == ")";
            if (one(t[i + (grouped ? 2 : 1)], {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--"}) ||
                one(t[i - (grouped ? 3 : 2)], {"++", "--"}))
                direct("write through alias " + w);
        }
        if (w == "[" && identifier(t[i - 1]))
        {
            int begin = i - 1, end = t.end(i) + 1;
            while (begin >= 2 && access(t[begin - 1]))
                begin -= 2;
            while (end < t.size() && (access(t[end]) || t[end] == "["))
                end = access(t[end]) ? end + 2 : t.end(end) + 1;
            bool write = one(t[end], {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--"}) ||
                         one(t[begin - 1], {"++", "--"});
            bool local = t.at(i - 2, {".", "position"}) && !access(t[i - 4]) && seen(t[i - 3], &Scope::positions);
            if (write && !local &&
                ((life && access(t[i - 2])) || (!access(t[i - 2]) && seen(t[i - 1], &Scope::aliases)) ||
                 (path == resident && one(fn, {"seed", "divide", "relocate", "retain_genome"}))))
                direct("write through " + t[i - 1]);
        }
        if (a.private_names.contains(w) && !(access(t[i - 1]) && seen(t[i - 2], &Scope::inputs)))
        {
            if (access(t[i + 1]))
            {
                auto& method = t[i + 2];
                auto& next = t[t.end(i + 3) + 1];
                if (t[i + 3] != "(" || access(next) || next == "[" ||
                    one(method, {"row", "data", "rates_at", "contacts_at", "mutable_rates", "record"}) ||
                    (a.queues.contains(w) && method != "drain"))
                    direct("direct " + w + "." + method);
            }
            else if (t[i + 1] == "[" || a.queues.contains(w))
                direct("direct " + w);
        }
        if (one(w, {"events", "ancestry"}) && access(t[i - 1]) && t[i + 1] == "[")
            direct("direct " + w);
        if ((shared || one(fn, {"advance_resident_cells", "drain_lineage_events"})) && t[i + 1] == "(" &&
            transfer(t, i))
        {
            bool download = w == "download_bytes";
            if (download && path.starts_with(pop + "output/") && bounded(t, i))
                continue;
            if (!(download ? one(fn, {"capture", "drain"}) : fn == "checkpoint") || !a.verified(scope.kind, fn))
                direct("raw transfer " + w);
        }
    }
    if (writer.writer && (require_plan || t.find(0, "Snapshot_Observations") < t.size()))
        for (auto& kind : Words{"Snapshot_Observations", writer.buffer_type, writer.sink_type, "visit"})
            if (std::ranges::count(t.words, kind) != 1)
                r.add("src/core/" + path, 1, "PC403", "expected one " + kind,
                      "Visit the complete observation plan once.");
}
} // namespace audit
