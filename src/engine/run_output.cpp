#include "run_output.h"
#include "output/snapshot_paths.h"

#include "checkpoint/archive.h"
#include "resident_population.h"
#include "run.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace PhysiCell
{
Run_Output::Directory_Lease::~Directory_Lease()
{
    if (!marker.empty())
    {
        std::error_code ignored;
        std::filesystem::remove(marker, ignored);
    }
}

void Run_Output::Directory_Lease::acquire(const std::string& path)
{
    std::filesystem::create_directories(path);
    auto requested = std::filesystem::path(path) / output_reservation;
    if (!std::filesystem::create_directory(requested))
        throw std::invalid_argument("Output directory is reserved for writing: " + path);
    marker = std::move(requested);

    for (const auto& entry : std::filesystem::directory_iterator(path))
    {
        const auto name = entry.path().filename().string();
        if (name == snapshot_paths::run_summary ||
            (snapshot_paths::is_manifest(name) || (name == snapshot_paths::lineage_events || name == snapshot_paths::fate_events)))
            throw std::invalid_argument("Output directory already contains published results: " + entry.path().string());
    }
}

void Run_Output::check_checkpoint_path(const std::filesystem::path& path,
                                      const PhysiCell_Settings& settings, bool writes_summary)
{
    if (!settings.enable_full_saves && !writes_summary && !settings.track_lineage)
        return;
    // Resolve directory aliases while preserving the destination entry itself.
    // Archive replaces the entry, and rejects existing symlinks.
    const auto output = std::filesystem::weakly_canonical(std::filesystem::absolute(settings.folder));
    const auto parent = std::filesystem::weakly_canonical(std::filesystem::absolute(path).parent_path());
    const auto relative = (parent / path.filename()).lexically_normal().lexically_relative(output);
    if (relative.empty())
        return;
    const auto first = relative.begin();
    const auto name = relative.filename().string();
    const bool directly_in_output = relative.parent_path().empty();
    if (*first == output_reservation ||
        (directly_in_output && ((writes_summary && name == snapshot_paths::run_summary) ||
                                (settings.track_lineage && (name == snapshot_paths::lineage_events || name == snapshot_paths::fate_events)) ||
                                (settings.enable_full_saves && snapshot_paths::is_snapshot_file(name)))))
        throw std::invalid_argument("Checkpoint path conflicts with simulation output: " + path.string());
}

void Run_Output::start(const PhysiCell_Settings& settings, const Run_Options& options)
{
    if (settings.enable_full_saves || options.output_directory || settings.track_lineage)
        directory.acquire(settings.folder);
    if (settings.track_lineage)
    {
        const auto folder = std::filesystem::path(settings.folder);
        fate_path = folder / snapshot_paths::fate_events;
        lineage.open(folder / snapshot_paths::lineage_events);
        lineage.exceptions(std::ios::failbit | std::ios::badbit);
        lineage.imbue(std::locale::classic());
        lineage << "time,event,cell_id,daughter_id\n";
    }
    until_snapshot = settings.full_save_interval;
    until_checkpoint = options.checkpoint_interval.value_or(0);
}

void Run_Output::write_insertions(double time, std::uint64_t first, std::size_t count)
{
    if (!lineage.is_open())
        return;
    lineage << std::setprecision(17);
    for (std::size_t row = 0; row < count; ++row)
        lineage << time << ",insertion," << first + row << ",\n";
    lineage.flush();
}

void Run_Output::write_lineage(double time, std::span<const BioFVM::lineage_event> events)
{
    if (events.empty())
        return;
    lineage << std::setprecision(17);
    for (const auto& event : events)
    {
        using BioFVM::lineage_event_kind;
        if (event.kind != lineage_event_kind::division && event.kind != lineage_event_kind::loss)
        {
            if (!fate.is_open())
            {
                fate.open(fate_path);
                fate.exceptions(std::ios::failbit | std::ios::badbit);
                fate.imbue(std::locale::classic());
                fate << std::setprecision(17) << "time,event,cell_id,phase_index,death_model_index\n";
            }
            if (event.kind == lineage_event_kind::origin_firing || event.kind == lineage_event_kind::synthesis_onset ||
                event.kind == lineage_event_kind::apoptosis_commitment)
            {
                const char* name = event.kind == lineage_event_kind::origin_firing ?
                                   "origin_firing" : event.kind == lineage_event_kind::synthesis_onset ?
                                   "synthesis_onset" : "apoptosis_commitment";
                fate << event.physical_time << ',' << name << ',' << event.cell << ",,\n";
                continue;
            }
            const bool phase = event.kind == lineage_event_kind::phase_change;
            fate << time << ',' << (phase ? "phase_change" : "death_onset") << ',' << event.cell << ',';
            if (phase)
                fate << event.daughter << ',';
            else
                fate << ',' << event.daughter;
            fate << '\n';
            continue;
        }
        const bool division = event.kind == lineage_event_kind::division;
        lineage << time << ',' << (division ? "division" : "loss") << ',' << event.cell << ',';
        if (division)
            lineage << event.daughter;
        lineage << '\n';
    }
    lineage.flush();
    if (fate.is_open())
        fate.flush();
}

void Run_Output::transfer_schedule(checkpoint::Archive& archive, double checkpoint_interval)
{
    archive.value(until_snapshot);
    archive.value(snapshot_index);
    auto interval = checkpoint_interval;
    auto remaining = until_checkpoint;
    archive.value(interval);
    archive.value(remaining);
    if (archive.loading() && interval == checkpoint_interval)
        until_checkpoint = remaining;
    if (!std::isfinite(until_snapshot) || !std::isfinite(until_checkpoint))
        throw std::runtime_error("Invalid checkpoint simulation clock");
}

std::optional<std::string> Run_Output::next_snapshot(const PhysiCell_Settings& settings, double dt)
{
    if (!settings.enable_full_saves)
        return std::nullopt;
    until_snapshot -= dt;
    if (until_snapshot >= 0.5 * dt)
        return std::nullopt;
    until_snapshot += settings.full_save_interval;
    std::ostringstream name;
    name << snapshot_paths::numbered_prefix << std::setw(8) << std::setfill('0') << ++snapshot_index;
    return name.str();
}

bool Run_Output::checkpoint_due(std::optional<double> interval, double dt)
{
    if (!interval)
        return false;
    until_checkpoint -= dt;
    if (until_checkpoint >= 0.5 * dt)
        return false;
    until_checkpoint += std::max(*interval, dt);
    return true;
}

void Run_Output::save_snapshot(const Resident_Population& cells, const std::string& folder,
                               const std::string& name, double time)
{
    using clock = std::chrono::steady_clock;
    const auto requested = clock::now();
    writer.finish();
    const auto ready = clock::now();
    cells.write_snapshot(folder + "/" + name, time, writer);
    wait_seconds += std::chrono::duration<double>(ready - requested).count();
    capture_seconds += std::chrono::duration<double>(clock::now() - ready).count();
}
}
