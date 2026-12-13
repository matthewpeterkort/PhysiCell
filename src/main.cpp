////////
// title: PhysiCell main
//
// language: C/C++
// date: 2015-2025
// license: BSD-3-Clause
// author: Paul Macklin
// modification: Elmar Bucher, Alexandre Bertin
// original source code: https://github.com/MathCancer/PhysiCell

#include "engine/run.h"

#include <charconv>
#include <exception>
#include <iostream>
#include <string_view>

int main(int argc, char** argv)
{
    const auto usage = [&]
    {
        std::cerr << "Usage: " << argv[0]
                  << " [settings.yaml [--run-dir DIRECTORY] [--snapshots on|off]"
                     " [--snapshot-format legacy|compact] [--gpus COUNT] [--capacity COUNT]"
                     " [--host-volume-slots COUNT] [--host-columns on|off]]\n";
        return 1;
    };

    try
    {
        PhysiCell::Run_Options options;
        options.context = PhysiCell::Cuda_Context::standalone;
        bool format_specified = false;
        for (int i = 2; i < argc; i += 2)
        {
            if (i + 1 == argc)
                return usage();
            const std::string_view key = argv[i];
            const std::string_view value = argv[i + 1];
            if (key == "--run-dir" && !options.output_directory && !value.empty())
                options.output_directory = value;
            else if (key == "--snapshots" && !options.snapshots && (value == "on" || value == "off"))
                options.snapshots = (value == "on");
            else if (key == "--host-columns" && !options.host_columns && (value == "on" || value == "off"))
                options.host_columns = (value == "on");
            else if ((key == "--gpus" && !options.devices) ||
                     (key == "--capacity" && !options.cell_capacity) ||
                     (key == "--host-volume-slots" && !options.host_volume_slots))
            {
                unsigned int count{};
                const auto end = value.data() + value.size();
                const auto [next, error] = std::from_chars(value.data(), end, count);
                if (error != std::errc{} || next != end || count == 0)
                    return usage();
                if (key == "--gpus")
                    options.devices = count;
                else if (key == "--capacity")
                    options.cell_capacity = count;
                else
                    options.host_volume_slots = count;
            }
            else if (key == "--snapshot-format" && !format_specified && (value == "legacy" || value == "compact"))
            {
                options.snapshot_format = value == "compact" ? PhysiCell::Snapshot_Format::compact
                                                              : PhysiCell::Snapshot_Format::legacy;
                format_specified = true;
            }
            else
                return usage();
        }
        PhysiCell::run_simulation(argc >= 2 ? argv[1] : "config/settings.yaml", options);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
