#pragma once

#include <optional>
#include <string>

namespace PhysiCell {

struct Run_Options
{
    std::optional<std::string> output_directory;
    std::optional<bool> snapshots;
};

void run_simulation(const std::string& path, const Run_Options& options = {});

}
