#include "simulation/run/run.h"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <cstddef>

int main(int argc, char** argv)
{
    const auto usage = [&]
    {
        std::cerr << "Usage: " << argv[0]
                  << " [--validate] [settings.yaml[#record]] [--run-dir DIRECTORY] [--snapshots on|off]"
                     " [--snapshot-format legacy|compact] [--gpus COUNT] [--capacity COUNT]"
                     " [--host-volume-slots COUNT] [--host-columns on|off]"
                     " [--checkpoint FILE --checkpoint-interval TIME] [--resume FILE]\n";
        return 1;
    };

    try
    {
        PhysiCell::Run_Options options;
        options.release_device_before_output_drain = true;
        bool format_specified = false;
        std::string path = "examples/tumor_immune/model.yaml";
        bool has_path = false;
        bool validate_only = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view key = argv[i];
            if (key == "--validate" && !validate_only)
            {
                validate_only = true;
                continue;
            }
            if (!key.starts_with('-') && !has_path)
            {
                path = key;
                has_path = true;
                continue;
            }
            if (++i == argc || std::string_view(argv[i]).starts_with("--"))
                return usage();
            const std::string_view value = argv[i];
            if (key == "--run-dir" && !options.output_directory && !value.empty())
                options.output_directory = value;
            else if (key == "--checkpoint" && !options.checkpoint_path && !value.empty())
                options.checkpoint_path = value;
            else if (key == "--resume" && !options.resume_from && !value.empty())
                options.resume_from = value;
            else if (key == "--checkpoint-interval" && !options.checkpoint_interval)
            {
                char* next = nullptr;
                errno = 0;
                const auto interval = std::strtod(argv[i], &next);
                if (errno || next == argv[i] || *next != '\0' || !std::isfinite(interval) || interval <= 0)
                    return usage();
                options.checkpoint_interval = interval;
            }
            else if (key == "--snapshots" && !options.snapshots && (value == "on" || value == "off"))
                options.snapshots = (value == "on");
            else if (key == "--host-columns" && !options.host_columns && (value == "on" || value == "off"))
                options.host_columns = (value == "on");
            else if ((key == "--gpus" && !options.devices) || (key == "--capacity" && !options.cell_capacity) ||
                     (key == "--host-volume-slots" && !options.host_volume_slots))
            {
                std::size_t count{};
                const auto end = value.data() + value.size();
                const auto [next, error] = std::from_chars(value.data(), end, count);
                if (error != std::errc{} || next != end || count == 0)
                    return usage();
                if (key == "--gpus")
                {
                    if (count > std::numeric_limits<unsigned int>::max())
                        return usage();
                    options.devices = static_cast<unsigned int>(count);
                }
                else if (key == "--capacity")
                    options.cell_capacity = count;
                else
                    options.host_volume_slots = count;
            }
            else if (key == "--snapshot-format" && !format_specified && (value == "legacy" || value == "compact"))
            {
                options.snapshot_format =
                    value == "compact" ? PhysiCell::Snapshot_Format::compact : PhysiCell::Snapshot_Format::legacy;
                format_specified = true;
            }
            else
                return usage();
        }
        if (validate_only)
            PhysiCell::validate_model(path, options);
        else
            PhysiCell::run_simulation(path, options);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
