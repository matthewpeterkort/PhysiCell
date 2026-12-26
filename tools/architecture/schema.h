#pragma once
#include "source.h"
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
namespace audit
{
inline const string baseline = "src/schema/wire-baseline.txt";
using Wire = std::map<string, Words>;
struct Schema
{
    Wire wire;
    std::optional<string> identifier;
    std::map<string, std::map<string, string>> attributes;
    std::map<string, std::pair<string, int>> locations;
    void fail(Report& r, const string& name, const string& reason) const
    {
        auto [path, line] = locations.contains(name) ? locations.at(name) : std::pair{baseline, 1};
        r.add(path, line, "PC002", reason,
              "Preserve existing wire slots and presence flags, append optional fields and run make flatbuffers.");
    }
    Schema(Report& r, const Files& files)
    {
        for (auto& [path, text] : files)
        {
            Tokens t(text);
            for (int i = 0; i < t.size(); ++i)
            {
                if (t[i] == "file_identifier")
                {
                    locations["file_identifier"] = {path, t.line(i)};
                    if (identifier || t[i + 1].size() != 6 || !t[i + 1].starts_with('"') || t[i + 2] != ";")
                        fail(r, "file_identifier", "invalid or duplicate file_identifier");
                    identifier = t[i + 1];
                }
                if (t[i] != "table" || t[i + 2] != "{")
                    continue;
                auto name = t[i + 1];
                locations[name] = {path, t.line(i)};
                if (wire.contains(name))
                    fail(r, name, "duplicate table " + name);
                auto& rows = wire[name];
                Names keys;
                int end = t.end(i + 2);
                for (int j = i + 3; j < end;)
                {
                    int stop = t.find(j, ";");
                    if (stop >= end || t[j + 1] != ":")
                    {
                        fail(r, name, "invalid field in " + name);
                        break;
                    }
                    string key = t[j], field = name + "." + key;
                    locations[field] = {path, t.line(j)};
                    if (!keys.insert(key).second)
                        fail(r, field, "duplicate " + field);
                    int after = j + 2;
                    if (t[after] == "[")
                        after = t.end(after);
                    string kind = t.join(j + 2, ++after);
                    if (one(kind, {"bool", "long", "double", "uint", "ulong"}) && !t.at(after, {"=", "null"}))
                        fail(r, field, field + " loses scalar presence");
                    string slot = key + ":" + kind;
                    Names attrs;
                    for (int k = after; k < stop; ++k)
                    {
                        if (t[k - 1] == "(" || t[k - 1] == ",")
                            attributes[field][t[k]] = t[k + 1] == ":" ? t[k + 2] : "true";
                        if (t.at(k, {"id", ":"}))
                            fail(r, field, "explicit slot ID");
                        if (t[k + 1] != ":")
                            attrs.insert(t[k]);
                    }
                    for (string flag : {"required", "mandatory", "preserve_empty", "deprecated"})
                        if (attrs.contains(flag))
                            slot += ":" + flag;
                    rows.push_back(slot);
                    j = stop + 1;
                }
                i = std::max(i, end);
            }
        }
    }
    void compare_generation(Report& r, const Schema& previous) const
    {
        if (identifier != previous.identifier)
            fail(r, "file_identifier", "configuration generation changed without a migration inventory");
    }
    void compare(Report& r, const Wire& previous) const
    {
        for (auto& [name, old] : previous)
        {
            if (!wire.contains(name))
            {
                fail(r, name, "removed wire table " + name);
                continue;
            }
            auto& now = wire.at(name);
            for (size_t i = 0; i < std::max(now.size(), old.size()); ++i)
            {
                string slot = i < now.size() ? now[i] : "<removed>";
                auto field = i < now.size() ? name + "." + slot.substr(0, slot.find(':')) : name;
                if (i < old.size() && old[i] != slot)
                    fail(r, field, name + " wire slot " + to_string(i) + " expected " + old[i] + ", found " + slot);
                if (i >= old.size() && (has(slot, ":required") || has(slot, ":mandatory")))
                    fail(r, field, field + " rejects old buffers");
            }
        }
    }
    // Before the first inventory, identical tables were consolidated and
    // two metadata slots retired. Check every old layout, including both
    // sides of each consolidation, against its replacement.
    void compare_before_inventory(Report& r, const Wire& previous) const
    {
        const std::map<string, string> renamed{
            {"NamedRate", "NamedValue"}, {"AdhesionAffinity", "NamedValue"},
            {"PressureInhibition", "ResponseCurve"}, {"MinimumBiomass", "ResponseCurve"},
            {"BiomassStoichiometry", "SubstrateCoefficient"}, {"CarbonTerm", "SubstrateCoefficient"},
            {"StudyInitialConditions", "InitialConditions"}};
        for (const auto& [name, fields] : previous)
        {
            const auto& current = renamed.contains(name) ? renamed.at(name) : name;
            auto slots = fields;
            for (size_t i = 0; i < slots.size(); ++i)
            {
                auto& slot = slots[i];
                auto type = slot.substr(slot.find(':') + 1);
                for (const auto& [from, to] : renamed)
                    if (type == from || type == "[" + from + "]")
                        slot.replace(slot.find(from, slot.find(':')), from.size(), to);
                if ((name == "Mechanics" && slot == "options:YamlValue") ||
                    (name == "FieldOptions" && slot == "dirichlet_nodes:YamlValue"))
                    slot = "legacy_" + slot + ":deprecated";
                if (wire.contains(current) && i < wire.at(current).size() &&
                    wire.at(current)[i] == slot + ":preserve_empty")
                    slot += ":preserve_empty";
            }
            compare(r, {{current, slots}});
        }
    }
    string attribute(const string& field, const string& key) const
    {
        auto it = attributes.find(field);
        if (it == attributes.end() || !it->second.contains(key)) return {};
        return it->second.at(key);
    }

    string reader(const string& field, const string& child, string args) const
    {
        if (!attribute(field, "inline_fields").empty()) return "read.inline_record(" + args + ");";
        if (!attribute(field, "scalar_or_vector").empty()) return "read.numbers(" + args + ");";
        auto member = attribute(field, "map_key");
        if (member.empty()) return "read(" + args + ");";
        auto pointer = [&](const string& quoted) {
            return ",&" + child + "T::" + quoted.substr(1, quoted.size() - 2);
        };
        args += "," + member + pointer(member);
        args += attribute(field, "sequence_role") == R"("repeated_updates")" ? ",true" : ",false";
        args += attribute(field, "preserve_empty").empty() ? ",false" : ",true";
        if (auto value = attribute(field, "map_value"); !value.empty())
        {
            args += pointer(value);
            if (!attribute(child + "." + value.substr(1, value.size() - 2), "preserve_empty").empty())
                args += pointer(value) + "_present";
        }
        return "read.entries(" + args + ");";
    }

    void adapters(Report& r, const Files& generated) const
    {
        Wire reflected;
        Files visits;
        for (auto& [path, text] : generated)
        {
            Tokens t(text);
            for (int i = 0; i < t.size(); ++i)
            {
                if (t[i] == "struct" && t.at(i + 2, {"::", "Traits", "{"}))
                {
                    auto name = t[i + 1];
                    int stop = t.end(i + 4);
                    int names = t.find(i + 5, "field_names");
                    if (names >= stop || !t.at(names + 1, {"=", "{"}))
                        continue;
                    auto& values = reflected[name];
                    for (int j = names + 3; j < t.end(names + 2); ++j)
                        if (t[j] != ",")
                            values.push_back(t[j]);
                }
                if (t.at(i, {"void", "visit", "("}) && t[i + 3].ends_with("T") &&
                    t.at(i + 4, {"&", "object", ",", "Reader", "&", "read", ")", "{"}))
                {
                    auto table = t[i + 3].substr(0, t[i + 3].size() - 1);
                    visits[table] += t.join(i + 12, t.end(i + 11));
                }
            }
        }
        Names ordinary, seen{"YamlValue", "NumberMap"};
        Words todo{"Model"};
        while (!todo.empty())
        {
            auto name = todo.back();
            todo.pop_back();
            if (!wire.contains(name) || !seen.insert(name).second)
                continue;
            auto& fields = wire.at(name);
            bool mapping = fields.size() == 2 && fields[0].starts_with("key:") && fields[1].starts_with("value:");
            if (!mapping)
                ordinary.insert(name);
            for (auto& slot : fields)
            {
                auto first = slot.find(':') + 1;
                auto kind = slot.substr(first, slot.find(':', first) - first);
                if (kind.starts_with('['))
                    kind = kind.substr(1, kind.size() - 2);
                if (!attribute(name + "." + slot.substr(0, first - 1), "map_key").empty())
                    ordinary.insert(kind);
                todo.push_back(kind);
            }
        }
        for (auto& [name, fields] : wire)
        {
            Words names;
            string body = "constexprauto&keys=" + name + "::Traits::field_names;";
            for (auto& slot : fields)
            {
                auto key = slot.substr(0, slot.find(':'));
                string child = slot.substr(key.size() + 1);
                child = child.substr(0, child.find(':'));
                if (child.starts_with('['))
                    child = child.substr(1, child.size() - 2);
                if (!wire.contains(child) && !one(child, {"bool", "double", "long", "ulong", "uint", "string"}))
                    fail(r, name + "." + key, "unsupported type " + child);
                auto index = to_string(names.size());
                names.push_back("\"" + key + "\"");
                if (has(slot, ":deprecated"))
                    continue;
                if (has(slot, ":preserve_empty"))
                    body += "object." + key + "_present=";
                body += reader(name + "." + key, child, "keys[" + index + "],object." + key);
            }
            if (!reflected.contains(name) || reflected.at(name) != names)
                fail(r, name, name + " C++ reflection slots differ from schema");
            if (ordinary.contains(name) && (!visits.contains(name) || visits.at(name) != body))
                fail(r, name, name + " YAML visitor differs from schema");
        }
        if (visits.size() != ordinary.size() || reflected.size() != wire.size())
            fail(r, "Model", "unexpected visitor or reflected table");
    }
};
inline Wire inventory(Report& r, const string& text, const string& original)
{
    Wire result;
    std::istringstream input(text);
    string line;
    while (std::getline(input, line))
    {
        std::istringstream row(line);
        string name;
        if (row >> name)
            result[name] = Words(std::istream_iterator<string>(row), {});
    }
    if (!result.contains("Model") || (!original.empty() && original != text))
        r.add(baseline, 1, "PC002", "missing or altered wire inventory", "Restore wire-baseline.txt from Git.");
    return result;
}
// Git refs and paths can contain shell metacharacters. Quote each argument separately.
inline string git(const Words& args)
{
    string command = "git";
    for (auto& arg : args)
    {
        command += " '";
        for (char c : arg)
            if (c == '\'')
                command += "'\\''";
            else
                command += c;
        command += "'";
    }
    auto close = [](FILE* pipe) { pclose(pipe); };
    std::unique_ptr<FILE, decltype(close)> stream(popen(command.c_str(), "r"), close);
    if (!stream)
        throw std::runtime_error("Cannot launch git " + args.front());
    string result;
    char buffer[4096];
    while (auto n = std::fread(buffer, 1, sizeof buffer, stream.get()))
        result.append(buffer, n);
    if (std::ferror(stream.get()) || pclose(stream.release()) != 0)
        throw std::runtime_error("PC002 failed to read schema history with " + command +
                                 ". Fetch the base and full history or set PHYSICELL_SCHEMA_BASE to a local commit.");
    if (result.ends_with('\n'))
        result.pop_back();
    return result;
}
struct History
{
    Files files;
    std::optional<string> inventory;
};
inline History previous_schemas(const string& ref, auto run)
{
    string rev = run(Words{"rev-parse", "--verify", "--end-of-options", ref + "^{commit}"});
    if (rev.empty())
        throw std::runtime_error("PC002 cannot resolve schema base " + ref);
    string base = run(Words{"merge-base", "HEAD", rev});
    if (base.empty())
        throw std::runtime_error("PC002 cannot find merge base with " + ref);
    History result;
    std::istringstream paths(run(Words{"ls-tree", "-rz", "--name-only", base, "src/schema"}));
    string path;
    while (std::getline(paths, path, '\0'))
        if (path.ends_with(".fbs"))
            result.files[path] = run(Words{"show", base + ":" + path});
        else if (path == baseline)
            result.inventory = run(Words{"show", base + ":" + path});
    if (!result.files.contains("src/schema/model.fbs"))
        throw std::runtime_error("PC002 missing model.fbs at schema base " + base);
    return result;
}
inline void check_schema(Report& r)
{
    std::istringstream paths(git({"ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.fbs"}));
    string path;
    while (std::getline(paths, path, '\0'))
        if (fs::path(path).parent_path() != "src/schema")
            r.add(path, 1, "PC002", "misplaced schema", "Move into src/schema/.");
    auto branch = std::getenv("GITHUB_BASE_REF");
    string ref = branch && *branch ? "origin/"s + branch : "HEAD";
    if (auto override_ref = std::getenv("PHYSICELL_SCHEMA_BASE"); override_ref && *override_ref)
        ref = override_ref;
    auto previous = previous_schemas(ref, git);
    auto original = previous.inventory ? *previous.inventory : git({"show", "HEAD:" + baseline});
    if (original.empty())
        throw std::runtime_error("PC002 empty wire inventory in Git");
    auto pinned = fs::exists(baseline) ? read(baseline) : "";
    if (pinned.ends_with('\n'))
        pinned.pop_back();
    Schema schema(r, sources("src/schema", "src/schema/", true));
    schema.compare(r, inventory(r, pinned, original));
    Schema history(r, previous.files);
    schema.compare_generation(r, history);
    if (previous.inventory)
        schema.compare(r, history.wire);
    else
        schema.compare_before_inventory(r, history.wire);
    schema.adapters(r, sources("src/generated/cpp/physicell_api"));
}
} // namespace audit
