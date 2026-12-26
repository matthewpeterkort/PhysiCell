#pragma once
#include "source.h"
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <memory>
namespace audit
{
inline const string baseline = "src/schema/wire-baseline.txt";
using Wire = std::map<string, Words>;
struct Schema
{
    Wire wire;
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
                body += "read(keys[" + index + "],object." + key + ");";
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
    command += " 2>/dev/null";
    auto close = [](FILE* pipe) { pclose(pipe); };
    std::unique_ptr<FILE, decltype(close)> stream(popen(command.c_str(), "r"), close);
    if (!stream)
        return {};
    string result;
    char buffer[4096];
    while (auto n = std::fread(buffer, 1, sizeof buffer, stream.get()))
        result.append(buffer, n);
    if (pclose(stream.release()) != 0)
        return {};
    if (result.ends_with('\n'))
        result.pop_back();
    return result;
}
inline Files previous_schemas(const string& ref, auto run)
{
    string rev = run(Words{"rev-parse", "--verify", "--end-of-options", ref + "^{commit}"});
    if (rev.empty())
        return {};
    string base = run(Words{"merge-base", "HEAD", rev});
    if (base.empty())
        base = rev;
    Files result;
    std::istringstream paths(run(Words{"ls-tree", "-rz", "--name-only", base, "src/schema"}));
    string path;
    while (std::getline(paths, path, '\0'))
        if (path.ends_with(".fbs"))
            result[path] = run(Words{"show", base + ":" + path});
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
    string original = git({"show", ref + ":" + baseline});
    auto pinned = fs::exists(baseline) ? read(baseline) : "";
    if (pinned.ends_with('\n'))
        pinned.pop_back();
    Schema schema(r, sources("src/schema", "src/schema/", true));
    schema.compare(r, inventory(r, pinned, original));
    auto override_ref = std::getenv("PHYSICELL_SCHEMA_BASE");
    if (original.empty())
        ref = "HEAD";
    if (override_ref && *override_ref)
        ref = override_ref;
    schema.compare(r, Schema(r, previous_schemas(ref, git)).wire);
    schema.adapters(r, sources("src/generated/cpp/physicell_api"));
}
} // namespace audit
