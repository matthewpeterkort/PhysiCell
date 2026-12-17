#pragma once

#include "output/snapshot_format.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace PhysiCell
{

enum class Cuda_Context
{
    shared,
    standalone
};

struct Run_Options
{
    std::optional<std::string> output_directory;
    std::optional<std::filesystem::path> checkpoint_path, resume_from;
    std::optional<double> checkpoint_interval;
    std::optional<bool> snapshots;
    std::optional<unsigned int> devices;
    std::optional<std::size_t> cell_capacity;
    std::optional<bool> host_columns;
    std::size_t host_volume_slots = 0;
    Snapshot_Format snapshot_format = Snapshot_Format::compact;
    Cuda_Context context = Cuda_Context::shared;
};

struct Gpu_Runtime_Options
{
    unsigned int devices = 1;
    bool host_columns = false;
    std::size_t host_volume_slots = 0;
    std::optional<std::size_t> cell_capacity;
    Cuda_Context context = Cuda_Context::shared;
    bool report_phase_times = false;
    bool report_field_transfers = false;
    bool report_state = false;
};

class Simulation
{
    struct State;
    std::unique_ptr<State> state;

  public:
    explicit Simulation(std::string path, const Run_Options& options = {});
    ~Simulation();
    Simulation(const Simulation&) = delete;
    Simulation& operator=(const Simulation&) = delete;

    [[nodiscard]] double time() const noexcept;
    // Stop at the first diffusion boundary at or beyond until, or the model horizon.
    void advance(double until);
    void checkpoint(const std::filesystem::path& path);
    // Restore into a newly constructed simulation before its first advance.
    void restore(const std::filesystem::path& path);
    // Complete the inclusive model horizon, publish output and release device state.
    void finish();
};

void run_simulation(const std::string& path, const Run_Options& options = {});
void validate_model(const std::string& path, const Run_Options& options = {});

} // namespace PhysiCell
