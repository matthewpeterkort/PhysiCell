////////
// title: PhysiCell main
//
// language: C/C++
// date: 2015-2025
// license: BSD-3-Clause
// author: Paul Macklin
// modification: Elmar Bucher, Alexandre Bertin
// original source code: https://github.com/MathCancer/PhysiCell

#include "run.h"

#include "cell_model/cell_definitions.h"
#include "cell_model/signal_behavior.h"
#include "checkpoint/input_fingerprint.h"
#include "extensions/model.h"
#include "config/initial_cell_csv.h"
#include "config/settings.h"
#include "config/initial_tissue.h"
#include "config/configure_cell_model.h"
#include "cuda/context.h"
#include "cuda/motion_grid.h"
#include "field/microenvironment.h"
#include "output/snapshot.h"
#include "resident_population.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace PhysiCell
{

static Gpu_Runtime_Options gpu_options(const Run_Options& options)
{
    return {
        .devices = options.devices.value_or(1),
        .host_columns = options.host_columns.value_or(false),
        .host_volume_slots = options.host_volume_slots,
        .cell_capacity = options.cell_capacity,
        .context = options.context,
        .report_phase_times = std::getenv("PHYSICELL_REPORT_PHASE_TIMES") != nullptr,
        .report_field_transfers = std::getenv("BIOFVM_REPORT_TRANSFERS") != nullptr,
        .report_state = std::getenv("PHYSICELL_REPORT_STATE") != nullptr,
    };
}

namespace
{
using clock = std::chrono::steady_clock;
using namespace BioFVM;

struct Scheduled_Insertion
{
    double step;
    std::vector<scheduled_cell> cells;
};

struct Prepared_Model
{
    Signal_Behavior signals;
    Initial_Tissue tissue;
    std::vector<Scheduled_Insertion> insertions;
    std::size_t insertion_count = 0;
};

struct Run_Model
{
    Microenvironment field;
    PhysiCell_Settings settings;
    Host_Random random;
    checkpoint::Inputs inputs;
    Cell_Definitions definitions;
    clock::time_point run_started{}, phase_start{};
    const Gpu_Runtime_Options runtime_options;
    const bool report_phases;

    explicit Run_Model(const Run_Options& options)
        : runtime_options(gpu_options(options)), report_phases(runtime_options.report_phase_times)
    {
    }

    void finish_phase(const char* name)
    {
        if (!report_phases)
            return;
        const auto now = clock::now();
        std::clog << "Phase wall time " << name << ' ' << std::chrono::duration<double>(now - phase_start).count()
                  << " s\n";
        phase_start = now;
    }

    void prepare_insertions(Config_Node schedule, Prepared_Model& prepared, bool validate_only)
    {
        if (!schedule)
            return;
        const auto events = schedule.items();
        if (events.empty())
            return;
        const auto& bounds = field.mesh.bounding_box;
        gpu_motion_grid grid{};
        grid.dimension = model_dimension(field.options.simulate_2D);
        set_grid_frame(grid, bounds.data());
        const auto dt = settings.time_steps.diffusion;
        const auto last_step = std::floor(std::nextafter(settings.max_time / dt,
            std::numeric_limits<double>::infinity()));
        for (const auto event : events)
        {
            const auto at = event.require("time").as_double();
            const auto step = std::ceil(std::nextafter(at / dt, 0.0));
            if (at < 0 || !std::isfinite(step) || step > last_step)
                throw std::invalid_argument("Scheduled cell time must be within the simulation horizon");
            const std::string path = event.require("positions").as_string();
            if (!validate_only)
                inputs.add(path);
            auto& batch = prepared.insertions.emplace_back(Scheduled_Insertion{step, {}}).cells;
            load_initial_cells_csv(path, prepared.signals, definitions, {
                [&](const Cell_Definition& definition, const std::array<double, 3>& position) {
                    const auto type = find_cell_definition_index(definitions, definition.type);
                    if (type < 0 || type > std::numeric_limits<resident_type_index>::max())
                        throw std::invalid_argument("Scheduled cell type exceeds the resident type range");
                    const auto point = model_cell_position(grid.dimension, position);
                    if (!std::all_of(position.begin(), position.end(), [](double x) { return std::isfinite(x); }) ||
                        !field.mesh.is_position_valid(point[0], point[1], point[2]))
                        throw std::invalid_argument("Scheduled cell position lies outside the configured domain");
                    scheduled_cell row{.position = {}, .type = static_cast<resident_type_index>(type)};
                    for (int axis = 0; axis < 3; ++axis)
                        row.position[axis] = import_coordinate(point[axis], bounds.data(), grid, axis);
                    batch.push_back(row);
                },
                [&] { return batch.size(); },
                [&](std::size_t row) { return definitions.ordered[batch[row].type]->type; },
                [](std::size_t, int, double, std::string_view) {
                    throw std::invalid_argument("Scheduled cell CSV rows use cell-type defaults");
                },
                [&](std::size_t count) { batch.reserve(count); }, true});
            if (batch.empty())
                throw std::invalid_argument("Scheduled cell CSV contains no cells");
            if (batch.size() > std::numeric_limits<std::size_t>::max() - prepared.insertion_count)
                throw std::length_error("Scheduled cell count overflows size_t");
            prepared.insertion_count += batch.size();
        }
        std::stable_sort(prepared.insertions.begin(), prepared.insertions.end(),
            [](const auto& a, const auto& b) { return a.step < b.step; });
    }

    Prepared_Model prepare_model(const std::string& path, const Run_Options& options)
    {
        run_started = phase_start = clock::now();
        Config_File config(path);
        const auto model = config.root();
        configure_run(model, settings, field, random, options.output_directory, options.snapshots);
        if (!options.validate_only && (settings.enable_full_saves || options.output_directory))
            create_output_directory(settings.folder);

        finish_phase("configuration");
        initialize_microenvironment(field);
        finish_phase("host_field");
        Prepared_Model prepared{configure_cell_model(model, field, definitions),
                                configure_initial_tissue(model, settings.cells_per_type), {}, 0};
        if (!options.validate_only)
        {
            inputs.add(path);
            if (prepared.tissue.positions)
                inputs.add(*prepared.tissue.positions);
            if (field.options.initial_field_file)
                inputs.add(field.options.initial_field_file->path);
            for (const auto rule : model.get("cell_rules").items())
                if (rule.get("enabled").as_bool())
                    inputs.add(std::filesystem::path(rule.get("folder").as_string()) /
                               rule.get("filename").as_string());
        }
        settings.extensions = extensions::configure({model.get("extensions"), definitions, field});
        prepare_insertions(model.get("cell_insertions"), prepared, options.validate_only);
        finish_phase("cell_types");
        return prepared;
    }
};
} // namespace

struct Simulation::State : Run_Model
{
    const std::string path;
    const Run_Options options;
    Async_Snapshot_Writer writer;
    std::unique_ptr<Resident_Population> cells;
    std::vector<Scheduled_Insertion> insertions;
    std::uint64_t next_insertion = 0;
    double time = 0;
    double until_snapshot = 0;
    double until_checkpoint = 0;
    std::uint64_t snapshot_index = 0;
    double snapshot_wait = 0, snapshot_capture = 0;
    clock::duration loop_time{};
    bool closed = false;

    State(std::string model, const Run_Options& requested)
        : Run_Model(requested), path(std::move(model)), options(requested)
    {
        if (options.validate_only)
            throw std::invalid_argument("A stepping simulation requires an executable model");
        if (options.checkpoint_interval.has_value() != options.checkpoint_path.has_value() ||
            (options.checkpoint_interval &&
             (!std::isfinite(*options.checkpoint_interval) || *options.checkpoint_interval <= 0)))
            throw std::invalid_argument("Supply a checkpoint path and a positive finite checkpoint interval together");
    }

    void start(checkpoint::Archive* resume = nullptr)
    {
        if (closed)
            throw std::logic_error("Simulation is closed");
        if (cells)
            return;
        closed = true;
        auto prepared = prepare_model(path, options);
        insertions = std::move(prepared.insertions);
        until_snapshot = settings.full_save_interval;
        until_checkpoint = options.checkpoint_interval.value_or(0);
        if (resume)
            transfer_clock(*resume);
        cells = std::make_unique<Resident_Population>(
            field, definitions, prepared.tissue, random, prepared.signals, settings, runtime_options,
            !resume && settings.enable_full_saves ? settings.folder + "/initial" : "", time, options.snapshot_format,
            writer, prepared.insertion_count);
        if (resume)
        {
            cells->transfer_state(*resume);
            resume->finish();
            if (settings.enable_full_saves && options.snapshot_format == Snapshot_Format::legacy)
                write_snapshot_mesh(settings.folder + "/initial_mesh0.mat", field.mesh);
        }
        finish_phase("resident_start");
        closed = false;
    }

    void transfer_clock(checkpoint::Archive& archive)
    {
        archive.expect<std::uint32_t>(sizeof(BioFVM::real), "precision");
        archive.expect<std::uint32_t>(sizeof(BioFVM::cell_slot), "slot width");
        archive.expect(inputs.fingerprint(), "model inputs");
        auto seed = random.seed();
        archive.value(seed);
        if (archive.loading())
            random.set_seed(seed);
        archive.value(time);
        archive.value(until_snapshot);
        archive.value(snapshot_index);
        auto interval = options.checkpoint_interval.value_or(0);
        auto remaining = until_checkpoint;
        archive.value(interval);
        archive.value(remaining);
        if (archive.loading() && interval == options.checkpoint_interval.value_or(0))
            until_checkpoint = remaining;
        if (!std::isfinite(time) || time < 0 || !std::isfinite(until_snapshot) || !std::isfinite(until_checkpoint))
            throw std::runtime_error("Invalid checkpoint simulation clock");
        if (!insertions.empty())
        {
            archive.value(next_insertion);
            if (archive.loading())
            {
                const auto step = std::round(time / settings.time_steps.diffusion);
                const auto due = std::lower_bound(insertions.begin(), insertions.end(), step,
                    [](const auto& event, double boundary) { return event.step < boundary; });
                if (next_insertion != static_cast<std::uint64_t>(due - insertions.begin()))
                    throw std::runtime_error("Invalid checkpoint scheduled insertion cursor");
                for (auto event = insertions.begin(); event != due; ++event)
                    std::vector<scheduled_cell>{}.swap(event->cells);
            }
        }
    }

    void save_checkpoint(const std::filesystem::path& destination)
    {
        writer.finish();
        checkpoint::Archive archive(destination, checkpoint::Archive::Mode::write);
        transfer_clock(archive);
        cells->transfer_state(archive);
        archive.finish();
    }

    void save_snapshot(const std::string& name)
    {
        const auto requested = clock::now();
        writer.finish();
        const auto ready = clock::now();
        cells->write_snapshot(settings.folder + "/" + name, time, writer);
        snapshot_wait += std::chrono::duration<double>(ready - requested).count();
        snapshot_capture += std::chrono::duration<double>(clock::now() - ready).count();
    }

    void step()
    {
        const auto dt = settings.time_steps.diffusion;
        if (!(time + dt > time))
            throw std::overflow_error("Diffusion step no longer advances the simulation clock");
        if (next_insertion < insertions.size())
        {
            const auto step = std::round(time / dt);
            while (next_insertion < insertions.size() && insertions[next_insertion].step <= step)
            {
                auto& batch = insertions[next_insertion].cells;
                cells->insert(batch);
                std::vector<scheduled_cell>{}.swap(batch);
                ++next_insertion;
            }
        }
        cells->advance(time);
        time += dt;
        if (settings.enable_full_saves)
        {
            until_snapshot -= dt;
            if (until_snapshot < 0.5 * dt)
            {
                until_snapshot += settings.full_save_interval;
                std::ostringstream name;
                name << "output" << std::setw(8) << std::setfill('0') << ++snapshot_index;
                save_snapshot(name.str());
            }
        }
        if (options.checkpoint_interval)
        {
            until_checkpoint -= dt;
            if (until_checkpoint < 0.5 * dt)
            {
                until_checkpoint += std::max(*options.checkpoint_interval, dt);
                save_checkpoint(*options.checkpoint_path);
            }
        }
    }

    bool in_horizon() const
    {
        if (time <= settings.max_time)
            return true;
        // An accumulated clock can round just beyond a configured final dose.
        return next_insertion < insertions.size() &&
            insertions[next_insertion].step == std::round(time / settings.time_steps.diffusion);
    }

    void finish();
};

Simulation::Simulation(std::string path, const Run_Options& options)
    : state(std::make_unique<State>(std::move(path), options))
{
}

Simulation::~Simulation() = default;

double Simulation::time() const noexcept
{
    return state->time;
}

void Simulation::advance(double until)
{
    if (!std::isfinite(until) || until < 0)
        throw std::invalid_argument("Advance time must be finite and nonnegative");
    auto& run = *state;
    run.start();
    run.closed = true;
    const auto started = clock::now();
    while (run.time < until && run.in_horizon())
        run.step();
    BioFVM::gpu_finish_pending_work();
    run.loop_time += clock::now() - started;
    run.closed = false;
}

void Simulation::checkpoint(const std::filesystem::path& path)
{
    state->start();
    state->save_checkpoint(path);
}

void Simulation::restore(const std::filesystem::path& path)
{
    if (state->cells || state->closed)
        throw std::logic_error("Restore requires a fresh simulation");
    checkpoint::Archive archive(path, checkpoint::Archive::Mode::read);
    state->start(&archive);
}

void Simulation::State::finish()
{
    using namespace BioFVM;
    start();
    closed = true;
    const auto started = clock::now();
    // The configured horizon is inclusive, including the step at time zero.
    while (in_horizon())
        step();
    gpu_finish_pending_work();
    if (report_phases)
        std::clog << "Phase wall time final_state_from_start "
                  << std::chrono::duration<double>(clock::now() - run_started).count() << " s\n";
    if (settings.enable_full_saves)
        save_snapshot("final");
    const auto final_count = cells->cell_count();
    const auto telemetry = field_telemetry(field.device_field());
    if (runtime_options.report_state)
        cells->report_state();
    if (report_phases)
        report_device_work(field.device_field());
    if (settings.enable_full_saves)
    {
        // Only the standalone executable owns the CUDA context. Its last
        // snapshot now owns everything needed to finish writing on the host.
        if (options.context == Cuda_Context::standalone)
        {
            const auto releasing = clock::now();
            cells->release_device_cells();
            field.release_device_field();
            gpu_release_standalone_context();
            if (report_phases)
                std::clog << "Phase wall time cuda_shutdown "
                          << std::chrono::duration<double>(clock::now() - releasing).count() << " s\n";
        }
        const auto draining = clock::now();
        writer.finish();
        const auto drained = clock::now();
        std::cout << "Snapshot capture wall time: " << snapshot_capture << " s\n"
                  << "Snapshot queue wait wall time: " << snapshot_wait << " s\n"
                  << "Snapshot final drain wall time: " << std::chrono::duration<double>(drained - draining).count()
                  << " s\n";
    }
    cells.reset();
    field.release_device_field();
    std::cout << "Simulated " << time << ' ' << settings.time_units << " with ";
    std::cout << final_count << " cells\n";
    const std::chrono::duration<double> elapsed = loop_time + (clock::now() - started);
    std::cout << "Simulation wall time: " << elapsed.count() << " s\n";
    if (runtime_options.report_field_transfers)
    {
        std::cout << "CUDA field uploads " << telemetry.uploads << ", downloads " << telemetry.downloads
                  << ", field bytes " << telemetry.field_bytes << '\n';
    }
    if (options.output_directory)
        write_run_summary(settings.folder + "/run.json",
                          {time, settings.time_units, final_count, elapsed.count(), settings.enable_full_saves});
}

void Simulation::finish()
{
    state->finish();
}

void run_simulation(const std::string& path, const Run_Options& options)
{
    if (!options.validate_only)
    {
        Simulation simulation(path, options);
        if (options.resume_from)
            simulation.restore(*options.resume_from);
        simulation.finish();
        return;
    }
    if (options.resume_from || options.checkpoint_path || options.checkpoint_interval)
        throw std::invalid_argument("Checkpoint and resume options require a simulation run");
    Run_Model model(options);
    const auto prepared = model.prepare_model(path, options);
    resident_diffusion_parameters(model.field, model.settings.time_steps.diffusion);
    validate_population(model.field, model.definitions, prepared.tissue, model.random, prepared.signals, model.settings,
                        model.runtime_options, options.snapshot_format, prepared.insertion_count);
    std::cout << "Validated " << path << " (fp" << sizeof(BioFVM::real) * 8 << ")\n";
}

} // namespace PhysiCell
