#pragma once

#include "cuda/mechanics_work.h"
#include "output/snapshot_format.h"

#include <cstddef>
#include <optional>
#include <string>

namespace PhysiCell {

enum class Cuda_Context { shared, standalone };

struct Run_Options
{
    std::optional<std::string> output_directory;
    std::optional<bool> snapshots;
    std::optional<unsigned int> devices;
    std::optional<bool> host_columns;
    unsigned int host_volume_slots = 0;
    Snapshot_Format snapshot_format = Snapshot_Format::compact;
    Cuda_Context context = Cuda_Context::shared;
};

struct Gpu_Runtime_Options
{
    unsigned int devices = 1;
    bool host_columns = false;
    unsigned int host_volume_slots = 0;
    std::optional<std::size_t> cell_capacity;
    std::optional<unsigned int> spring_degree;
    unsigned int mechanics_bin_width = 10;
    std::optional<BioFVM::mechanics_work_mode> mechanics_work;
    Cuda_Context context = Cuda_Context::shared;
    bool report_phase_times = false;
    bool report_field_transfers = false;
    bool report_state = false;
};

Gpu_Runtime_Options read_gpu_runtime_options();

void run_simulation(const std::string& path, const Run_Options& options = {});

}
