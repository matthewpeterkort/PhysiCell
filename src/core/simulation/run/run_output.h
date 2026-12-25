#pragma once

#include "io/snapshot/snapshot.h"
#include "simulation/field/host/boundary.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>

namespace BioFVM { struct wash_receipt; }

namespace PhysiCell
{
class Resident_Population;
struct PhysiCell_Settings;
struct Run_Options;
namespace checkpoint { class Archive; }

class Run_Output
{
    struct Directory_Lease
    {
        std::filesystem::path marker;
        ~Directory_Lease();
        void acquire(const std::string& path);
    } directory;

    std::ofstream lineage, fate, medium, wash, cargo;
    std::filesystem::path fate_path;
    double until_snapshot = 0;
    double until_checkpoint = 0;
    std::uint64_t snapshot_index = 0;

public:
    Async_Snapshot_Writer writer;
    double wait_seconds = 0;
    double capture_seconds = 0;

    void start(const PhysiCell_Settings& settings, const Run_Options& options);
    static void check_checkpoint_path(const std::filesystem::path& path,
                                      const PhysiCell_Settings& settings, bool writes_summary);
    void write_insertions(double time, std::uint64_t first, std::size_t count);
    void write_wash(double time, const BioFVM::wash_receipt& receipt);
    void write_medium(double time, std::span<const BioFVM::Medium_Receipt> receipts);
    void write_lineage(double time, std::span<const BioFVM::lineage_event> events);
    void transfer_schedule(checkpoint::Archive& archive, double checkpoint_interval);
    std::optional<std::string> next_snapshot(const PhysiCell_Settings& settings, double dt);
    bool checkpoint_due(std::optional<double> interval, double dt);
    void save_snapshot(const Resident_Population& cells, const std::string& folder,
                       const std::string& name, double time);
};
}
