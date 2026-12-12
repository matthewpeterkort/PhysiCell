#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace PhysiCell {

struct Run_Options
{
    std::optional<std::string> output_directory;
    std::optional<bool> snapshots;
};

enum class Mechanics_Work_Mode { dense, spatial, slab };

struct Gpu_Runtime_Options
{
    std::optional<std::size_t> cell_capacity;
    std::optional<unsigned int> spring_degree;
    unsigned int mechanics_bin_width = 10;
    std::optional<Mechanics_Work_Mode> mechanics_work;
    bool report_phase_times = false;
    bool report_field_transfers = false;
};

Gpu_Runtime_Options read_gpu_runtime_options();

void run_simulation(const std::string& path, const Run_Options& options = {});

}
