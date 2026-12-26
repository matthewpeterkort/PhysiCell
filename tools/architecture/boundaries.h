#pragma once
#include "source.h"
#include <queue>

namespace audit
{
using Graph = std::map<string, std::map<string, int>>;
inline bool layer(const string& path, const string& part)
{
    return path.starts_with("simulation/") && has(path, "/" + part + "/");
}
inline bool host(const string& path)
{
    return prefix(path, {"io/input/", "simulation/run/"}) || layer(path, "input") || layer(path, "setup");
}
inline string role(const string& path)
{
    string result;
    if (path.starts_with("simulation/"))
        for (const auto& part : fs::path(path).parent_path())
            if (one(part.string(), {"input", "setup", "model", "device", "state", "storage"}))
                result = part.string();
    return result;
}
inline bool config(const string& path)
{
    return prefix(path, {"physicell_api/", "flatbuffers/"});
}
inline bool cell(const string& path)
{
    return prefix(path, {"simulation/cell/", "simulation/intracellular/records/", "simulation/intracellular/device/",
                         "simulation/mechanics/contact/", "simulation/mechanics/motion/", "simulation/mechanics/plate/",
                         "simulation/mechanics/voronoi/"});
}
inline string forbidden(const string& a, const string& b)
{
    if (a == b)
        return "project include cycle";
    if (b == "yaml.h" && !a.starts_with("io/input/"))
        return "libyaml belongs only in the input loader";
    if (config(b) && !host(a))
        return "FlatBuffers configuration is host-only";
    if (a.starts_with("simulation/primitives/") && !b.starts_with("simulation/primitives/") &&
        !one(b, {"simulation/precision.h", "gpu/host_device.h"}))
        return "unexpected primitive dependency";
    bool field = prefix(a, {"simulation/field/records/", "simulation/field/device/", "simulation/field/device.h"});
    if ((field || layer(a, "device") || (cell(a) && !host(a) && !layer(a, "model"))) &&
        (host(b) || b.starts_with("io/") || layer(b, "population") || layer(b, "state")))
        return "local mechanisms cannot depend on population or orchestration";
    if (field && cell(b) && !layer(b, "model"))
        return "field code cannot own cell biology";
    if (layer(a, "model") && (host(b) || layer(b, "population") || (!translation_unit(fs::path(a).extension().string()) && layer(b, "device"))))
        return "model declarations cannot import parsing, setup, population or device code";
    if ((layer(a, "storage") || layer(a, "state")) && host(b))
        return "resident storage cannot import parsing or host setup";
    auto from = role(a), to = role(b);
    if (from.empty() || to.empty() || from == to || (one(from, {"input", "setup"}) && to == "model") ||
        (from == "storage" && one(to, {"state", "device"})))
        return {};
    return from + "/ cannot depend on " + to + "/";
}
inline void boundaries(Report& r, const Graph& graph)
{
    for (auto& [owner, edges] : graph)
    {
        size_t limit = owner == "simulation/population/state.h" ? 25 : 20;
        if (header(fs::path(owner).extension().string()) && edges.size() > limit)
        {
            std::vector<int> lines;
            for (auto& [_, line] : edges)
                lines.push_back(line);
            std::ranges::sort(lines);
            r.add("src/core/" + owner, lines[limit], "PC501",
                  to_string(lines.size()) + " direct project includes (limit " + to_string(limit) + ")",
                  "Move implementation includes to a source file.");
        }
        Names seen{owner};
        std::queue<std::pair<string, string>> todo;
        todo.emplace(owner, "");
        while (!todo.empty())
        {
            auto [source, chain] = todo.front();
            todo.pop();
            if (!graph.contains(source))
                continue;
            for (auto& [target, line] : graph.at(source))
            {
                auto trace = chain + source + ":" + to_string(line) + " -> ";
                string reason = forbidden(owner, target);
                bool archive = owner.starts_with("io/checkpoint/") && target.starts_with("simulation/");
                if (archive)
                    reason = "checkpoint archive depends on simulation state";
                auto pos = target.rfind("/detail/");
                if (source == owner && pos != string::npos && !owner.starts_with(target.substr(0, pos + 1)))
                    reason = "private header outside its owner " + target.substr(0, pos + 1);
                if (!reason.empty())
                    r.add("src/core/" + source, line, archive ? "PC402" : "PC501", reason + " (" + trace + target + ")",
                          "Remove the dependency on " + target + " and pass the required values to " + owner + ".");
                else if (seen.insert(target).second)
                    todo.emplace(target, trace);
            }
        }
    }
}
inline string resolve(const Files& files, const string& path, const string& dep)
{
    for (auto base : {fs::path("src/core") / fs::path(path).parent_path(), fs::path("src/core"), fs::path()})
    {
        auto full = (base / dep).lexically_normal().generic_string();
        if (full.starts_with("src/core/") && files.contains(full.substr(9)))
            return full.substr(9);
        for (string dir : {"src/generated/cpp/", "third_party/flatbuffers/include/"})
            if (full.starts_with(dir))
                return full.substr(dir.size());
        if (full.starts_with("tests/") && files.contains(full))
            return full;
    }
    return fs::path(dep).lexically_normal().generic_string();
}
inline bool vendor(const Tokens& t, int i)
{
    auto& w = t[i];
    if (one(w, {"__CUDA_ARCH__", "__CUDACC__", "__SYCL_DEVICE_ONLY__", "__HIP_DEVICE_COMPILE__", "KOKKOS_ENABLE_CUDA",
                "KOKKOS_ENABLE_SYCL", "KOKKOS_ENABLE_HIP", "__global__", "__device__", "__host__", "threadIdx",
                "blockIdx", "blockDim", "gridDim", "__syncwarp", "__syncthreads"}) ||
        w.starts_with("PHYSICELL_EXPECT_"))
        return true;
    if (t[i + 1] == "::" && one(w, {"cuda", "thrust", "cub", "sycl", "oneapi", "hip"}))
        return true;
    if (t[i + 1] != "(")
        return false;
    for (string name : {"cu", "cuda", "hip"})
        if (w.starts_with(name) && w.size() > name.size() && std::isupper((unsigned char)w[name.size()]))
            return true;
    return one(w, {"cuda_stream", "sycl_queue", "hip_stream"});
}
inline Graph includes(Report& r, const Files& files)
{
    Graph g;
    for (auto& [path, src] : files)
    {
        Tokens t(src);
        auto& edges = g[path];
        bool portable = prefix(path, {"simulation/", "tests/"});
        for (int i = 0; i < t.size(); ++i)
        {
            string dep;
            bool quoted = false;
            auto reject = [&](string msg)
            {
                r.add((path.starts_with("tests/") ? "" : "src/core/") + path, t.line(i), "PC501", msg,
                      "Use the portable GPU interface and keep vendor operations in gpu/.");
            };
            if (t.at(i, {"#", "include"}))
            {
                quoted = t[i + 2].starts_with('"');
                if (quoted)
                    dep = t[i + 2].substr(1, t[i + 2].size() - 2);
                else if (t[i + 2] == "<")
                    dep = t.join(i + 3, t.find(i + 3, ">"));
                else
                    continue;
                if (portable &&
                    prefix(dep, {"cuda/", "cuda_", "cuda.", "thrust/", "cub/", "sycl/", "oneapi/", "hip/", "rocprim/"}))
                    reject("backend-specific include " + dep);
                dep = resolve(files, path, dep);
                if (portable && prefix(dep, {"gpu/cuda/", "gpu/sycl/"}))
                    reject("backend-specific include " + dep);
                if (path.starts_with("gpu/") && !dep.starts_with("gpu/") &&
                    (files.contains(dep) || fs::is_regular_file(dep)))
                    reject("GPU runtime depends on " + dep);
            }
            else if (t[i + 1] == "::" && one(t[i], {"flatbuffers", "physicell_api"}))
                dep = t[i] + "/<type>";
            else if (t[i].starts_with("yaml_") && t[i].ends_with("_t"))
                dep = "yaml.h";
            else
            {
                if (portable && vendor(t, i))
                    reject("backend-specific operation " + t[i]);
                continue;
            }
            if (files.contains(dep) || config(dep) || dep == "yaml.h")
                edges.try_emplace(dep, t.line(i));
            else if (path.starts_with("simulation/primitives/") &&
                     (quoted || !one(dep, {"algorithm", "array", "bit", "cmath", "cstddef", "cstdint", "limits",
                                           "type_traits", "utility"})))
                r.add("src/core/" + path, t.line(i), "PC501", "unexpected primitive dependency " + dep,
                      "Use only scalar inputs and standard math headers.");
        }
    }
    return g;
}
inline void schemas(Report& r, const Files& files)
{
    Names seen;
    Words pending{"model.fbs"};
    while (!pending.empty())
    {
        auto path = pending.back();
        pending.pop_back();
        if (!files.contains(path) || !seen.insert(path).second)
            continue;
        Tokens t(files.at(path));
        for (int i = 0; i < t.size(); ++i)
            if (t[i] == "include" && t[i + 1].starts_with('"'))
                pending.push_back((fs::path(path).parent_path() / t[i + 1].substr(1, t[i + 1].size() - 2))
                                      .lexically_normal()
                                      .string());
    }
    for (auto& [path, _] : files)
        if (has(path, "/") || !seen.contains(path))
            r.add("src/schema/" + path, 1, "PC701", "unreachable or nested schema",
                  "Include the top-level schema from model.fbs and run make flatbuffers.");
}
inline void registration(Report& r, const Files& files, const Words& cpu, const Words& gpu, const string& backend)
{
    std::map<string, int> counts;
    for (auto list : {&cpu, &gpu})
        for (auto& path : *list)
            if (path.starts_with("src/core/"))
                ++counts[path.substr(9)];
    for (auto& [path, _] : files)
        if (translation_unit(fs::path(path).extension().string()) && !path.starts_with("tests/"))
            counts.try_emplace(path);
    for (auto& [path, count] : counts)
    {
        int expected = files.contains(path) && translation_unit(fs::path(path).extension().string()) &&
                       path != "gpu/"s + (backend == "sycl" ? "cuda" : "sycl") + "/context.cpp";
        bool device =
            (prefix(path, {"gpu/", "simulation/spatial/"}) || layer(path, "device") || layer(path, "population")) &&
            !host(path);
        if (count != expected || (expected && device != (std::ranges::find(gpu, "src/core/" + path) != gpu.end())))
            r.add("src/core/" + path, 1, "PC702",
                  count != expected
                      ? "listed " + to_string(count) + " times for " + backend + ", expected " + to_string(expected)
                      : "wrong host/device compilation rule",
                  "Correct the " + (device ? "device"s : "host"s) + " list in make/engine.mk.");
    }
}
// Remove entries as the remaining Python examples are retired.
inline const Names python_examples = {
    "examples/glioblastoma/glioblastoma.ipynb",
    "examples/glioblastoma/pbt025.py",
    "examples/glioblastoma/prepare.py",
    "examples/glioblastoma/summarize.py",
    "examples/glioblastoma/view.py",
    "examples/metabolism/glucose_report.py",
    "examples/tumor_immune_extended/prepare.py",
};

inline void examples(Report& r, const fs::path& root, Names remaining = python_examples)
{
    for (const auto& entry : fs::recursive_directory_iterator(root / "examples"))
    {
        auto path = entry.path().lexically_relative(root).generic_string();
        if ((path.ends_with(".py") || path.ends_with(".ipynb")) && !entry.is_directory() && !remaining.erase(path))
            r.add(path, 1, "PC703", "new Python script or notebook in examples/",
                  "Keep Python scripts and notebooks outside examples/.");
    }
    for (const auto& path : remaining)
        r.add(path, 1, "PC703", "stale Python example allowlist entry",
              "Remove this path from python_examples in tools/architecture/boundaries.h.");
}

inline void test_registration(Report& r, const fs::path& root, const Names& tests)
{
    const auto dir = root / "tests/cpp";
    for (const auto& entry : fs::recursive_directory_iterator(dir))
    {
        auto path = entry.path().lexically_relative(dir).generic_string();
        if (translation_unit(entry.path().extension().string()) && entry.is_regular_file() &&
            !one(path, {"components/components.cpp", "schema_reader.cpp"}) && !tests.contains(path))
            r.add("tests/cpp/" + path, 1, "PC704", "unregistered C++ test", "Register the test in make/tests.mk.");
    }
}
} // namespace audit
