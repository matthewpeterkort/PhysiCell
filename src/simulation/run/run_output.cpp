#include "run_output.h"
#include "io/snapshot/snapshot_paths.h"

#include "io/checkpoint/archive.h"
#include "simulation/population/setup/resident_population.h"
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
        if (name == snapshot_paths::run_summary || snapshot_paths::is_manifest(name) ||
            name == snapshot_paths::lineage_events || name == snapshot_paths::fate_events ||
            name == snapshot_paths::medium_events || name == snapshot_paths::wash_cells || name == snapshot_paths::wash_cargo)
            throw std::invalid_argument("Output directory already contains published results: " + entry.path().string());
    }
}

void Run_Output::check_checkpoint_path(const std::filesystem::path& path,
                                      const PhysiCell_Settings& settings, bool writes_summary)
{
    if (!settings.enable_full_saves && !writes_summary && !settings.track_lineage && !settings.track_medium)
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
                                (settings.track_medium && name == snapshot_paths::medium_events) ||
                                (!settings.plate_washes.empty() && (name == snapshot_paths::wash_cells || name == snapshot_paths::wash_cargo)) ||
                                (settings.enable_full_saves && snapshot_paths::is_snapshot_file(name)))))
        throw std::invalid_argument("Checkpoint path conflicts with simulation output: " + path.string());
}

void Run_Output::start(const PhysiCell_Settings& settings, const Run_Options& options)
{
    writer.flux_columns = settings.flux_columns;
    if (settings.enable_full_saves || options.output_directory || settings.track_lineage || settings.track_medium)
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
    if (!settings.plate_washes.empty())
    {
        const auto folder = std::filesystem::path(settings.folder);
        wash.open(folder / snapshot_paths::wash_cells);
        cargo.open(folder / snapshot_paths::wash_cargo);
        for (auto* table : {&wash, &cargo})
        {
            table->exceptions(std::ios::failbit | std::ios::badbit);
            table->imbue(std::locale::classic());
            *table << std::setprecision(17);
        }
        wash << "time,cell_id,generation,plate_gap_um,plate_attached,dead,discarded\n";
        cargo << "time,cell_id,generation,quantity,amount_fmol\n";
    }
    if (settings.track_medium)
    {
        medium.open(std::filesystem::path(settings.folder) / snapshot_paths::medium_events);
        medium.exceptions(std::ios::failbit | std::ios::badbit);
        medium.imbue(std::locale::classic());
        medium << std::setprecision(17) << "time,sequence,substrate_index,action,fraction,fresh_concentration,voxels,before_sum,after_sum";
        if (settings.dynamic_fill) medium << ",before_ml,withdrawn_ml,evaporated_ml,added_ml,after_ml";
        if (settings.spatial_fill) medium << ",withdrawn_fmol";
        medium << '\n';
    }
    until_snapshot = settings.full_save_interval;
    until_checkpoint = options.checkpoint_interval.value_or(0);
}

void Run_Output::write_wash(double time, const BioFVM::wash_receipt& receipt)
{
    std::size_t i = 0;
    for (const auto& cell : receipt.cells)
    {
        wash << time << ',' << cell.id << ',' << cell.generation << ',' << cell.plate.gap_um << ','
             << cell.plate.attached << ',' << cell.dead << ',' << cell.discarded << '\n';
        if (!cell.discarded) continue;
        lineage << std::setprecision(17) << time << ",wash_loss," << cell.id << ",\n";
        for (const auto& name : receipt.quantities)
        {
            const auto amount = receipt.amounts.at(i++);
            if (amount != 0)
                cargo << time << ',' << cell.id << ',' << cell.generation << ',' << std::quoted(name, '"', '"')
                      << ',' << amount << '\n';
        }
    }
    if (i != receipt.amounts.size()) throw std::logic_error("Unmatched wash inventory");
    wash.flush();
    cargo.flush();
    lineage.flush();
}

void Run_Output::write_medium(double time, std::span<const BioFVM::Medium_Receipt> receipts)
{
    for (const auto& receipt : receipts)
    {
        const auto& change = receipt.change;
        const auto* action = change.action == BioFVM::Medium_Action::replace ? "replace" :
                             change.action == BioFVM::Medium_Action::evaporate ? "evaporate" :
                             change.action == BioFVM::Medium_Action::transfer ? "transfer" : "return";
        medium << time << ',' << receipt.sequence << ',' << change.substrate << ',' << action << ',' << change.fraction << ',';
        if (change.action == BioFVM::Medium_Action::replace || change.action == BioFVM::Medium_Action::transfer)
            medium << change.fresh;
        medium << ',' << receipt.voxels << ',' << receipt.before_sum << ',' << receipt.after_sum;
        const auto& v = receipt.liquid;
        if (v.before_ml)
            medium << ',' << v.before_ml << ',' << v.withdrawn_ml << ',' << v.evaporated_ml << ',' << v.added_ml
                   << ',' << v.after_ml;
        if (receipt.withdrawn_fmol >= 0) medium << ',' << receipt.withdrawn_fmol;
        medium << '\n';
    }
    medium.flush();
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
            if (event.kind == lineage_event_kind::live_extrusion)
            {
                fate << event.physical_time << ",live_extrusion," << event.cell << ",,\n";
                continue;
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
            if (event.kind == lineage_event_kind::cytokinesis_failure ||
                event.kind == lineage_event_kind::mitotic_slippage || event.kind == lineage_event_kind::missegregation)
            {
                const char* name = event.kind == lineage_event_kind::cytokinesis_failure ? "cytokinesis_failure" :
                    event.kind == lineage_event_kind::mitotic_slippage ? "mitotic_slippage" : "missegregation";
                fate << time << ',' << name << ',' << event.cell << ",,\n";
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
