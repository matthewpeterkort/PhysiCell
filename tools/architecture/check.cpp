#include "schema.h"
#include "boundaries.h"
#include "links.h"
#include "records.h"
#include "simulation.h"
#include "sites.h"
#include <iostream>

int main(int argc, char** argv)
try
{
    using namespace audit;
    Report report;
    retirement(report, ".");
    string mode = argc > 1 ? argv[1] : "";
    if (mode == "schema")
        check_schema(report);
    else if (mode == "repository")
    {
        examples(report, ".");
        test_registration(report, ".", Names(argv + 2, argv + argc));
    }
    else if (mode == "links")
    {
        Names tracked;
        string path;
        while (std::getline(std::cin, path, '\0'))
            tracked.insert(path);
        if (tracked.empty())
            throw std::runtime_error("Expected git ls-files -z on stdin");
        links_check(report, fs::current_path(), tracked);
    }
    else if (mode == "includes" && argc >= 3 && one(argv[2], {"cuda", "sycl"}))
    {
        auto files = sources("src/core");
        files.merge(sources("tests/cpp/components", "tests/cpp/components/"));
        Words cpu, gpu;
        auto* list = &cpu;
        for (int i = 3; i < argc; ++i)
        {
            if (argv[i] == "--device"s)
                list = &gpu;
            else if (argv[i] != "--host"s)
                list->emplace_back(argv[i]);
        }
        boundaries(report, includes(report, files));
        registration(report, files, cpu, gpu, argv[2]);
        schemas(report, sources("src/schema", "", true));
    }
    else if (mode == "state")
    {
        Index index(sources("src/core"));
        records(report, index);
        Lifecycle{report, index}.check();
        for (auto& [path, unit] : index.units)
        {
            sites(report, index, path, unit);
            if (path.starts_with("simulation/"))
                simulation(report, path, unit);
        }
    }
    else
        throw std::runtime_error("Expected schema, state, links, repository [tests...] or "
                                 "includes <cuda|sycl> --host ... --device ...");
    for (auto& message : report.errors)
        std::cerr << message << '\n';
    return report.errors.empty() ? 0 : 1;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 2;
}
