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

#include "cell_model/cell.h"
#include "cell_model/signal_behavior.h"
#include "config/settings.h"
#include "config/initial_tissue.h"
#include "config/model_setup.h"
#include "cuda/runtime.h"
#include "microenvironment/microenvironment.h"
#include "output/snapshot.h"
#include "resident_population.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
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

struct Prepared_Model
{
    Signal_Behavior signals;
    Initial_Tissue tissue;
};

struct Run_Model
{
    Microenvironment field;
    PhysiCell_Settings settings;
    Host_Random random;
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
                                configure_initial_tissue(model, settings.cells_per_type)};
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
    double time = 0;
    double until_snapshot = 0;
    std::uint64_t snapshot_index = 0;
    double snapshot_wait = 0, snapshot_capture = 0;
    clock::duration loop_time{};
    bool closed = false;

    State(std::string model, const Run_Options& requested)
        : Run_Model(requested), path(std::move(model)), options(requested)
    {
        if (options.validate_only)
            throw std::invalid_argument("A stepping simulation requires an executable model");
    }

    void start()
    {
        if (closed)
            throw std::logic_error("Simulation is closed");
        if (cells)
            return;
        closed = true;
        const auto prepared = prepare_model(path, options);
        cells = std::make_unique<Resident_Population>(
            field, definitions, prepared.tissue, random, prepared.signals, settings, runtime_options,
            settings.enable_full_saves ? settings.folder + "/initial" : "", time, options.snapshot_format, writer);
        until_snapshot = settings.full_save_interval;
        finish_phase("resident_start");
        closed = false;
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
    while (run.time < until && run.time <= run.settings.max_time)
        run.step();
    BioFVM::gpu_finish_pending_work();
    run.loop_time += clock::now() - started;
    run.closed = false;
}

void Simulation::State::finish()
{
    using namespace BioFVM;
    start();
    closed = true;
    const auto started = clock::now();
    // The configured horizon is inclusive, including the step at time zero.
    while (time <= settings.max_time)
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
        Simulation(path, options).finish();
        return;
    }
    Run_Model model(options);
    const auto prepared = model.prepare_model(path, options);
    resident_diffusion_parameters(model.field, model.settings.time_steps.diffusion);
    validate_population(model.field, model.definitions, prepared.tissue, model.random, prepared.signals, model.settings,
                        model.runtime_options, options.snapshot_format);
    std::cout << "Validated " << path << " (fp" << sizeof(BioFVM::real) * 8 << ")\n";
}

} // namespace PhysiCell
