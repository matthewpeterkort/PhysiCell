#pragma once

#include "io/snapshot/snapshot_format.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace PhysiCell
{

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
    bool release_device_before_output_drain = false;
};

class Simulation
{
    // Only the synchronous overload can borrow the caller's buffer.
    friend void run_simulation(std::span<const std::uint8_t>, const Run_Options&);
    Simulation(std::span<const std::uint8_t> buffer, const Run_Options& options);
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
void run_simulation(std::span<const std::uint8_t> buffer, const Run_Options& options = {});
void validate_model(std::span<const std::uint8_t> buffer);
void validate_model(const std::string& path, const Run_Options& options = {});

} // namespace PhysiCell
