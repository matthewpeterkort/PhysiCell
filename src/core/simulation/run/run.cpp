////////
// title: PhysiCell main
//
// language: C/C++
// date: 2015-2025
// license: BSD-3-Clause
// author: Paul Macklin
// modification: Elmar Bucher, Alexandre Bertin
// original source code: https://github.com/MathCancer/PhysiCell

#include "io/input/config_resolution.h"
#include "run.h"
#include "simulation/field/input/tissue_biology.h"
#include "io/snapshot/snapshot_paths.h"

#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/signal_behavior.h"
#include "io/checkpoint/input_fingerprint.h"
#include "simulation/run/input/settings.h"
#include "simulation/model/host_random.h"
#include "io/input/model_config.h"
#include "simulation/population/input/initial_tissue.h"
#include "simulation/model/initial_tissue.h"
#include "simulation/cell/input/configure_cell_model.h"
#include "simulation/cell/input/rules/load.h"
#include "gpu/context.h"
#include "simulation/field/host/microenvironment.h"
#include "io/snapshot/snapshot.h"
#include "simulation/population/setup/resident_population.h"
#include "simulation/field/setup/pack.h"
#include "run_output.h"
#include "insertion_schedule.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>

namespace PhysiCell
{

static Gpu_Runtime_Options gpu_options(const Run_Options& options, bool diagnostics = true)
{
    return {
        .devices = options.devices.value_or(1),
        .host_columns = options.host_columns.value_or(false),
        .host_volume_slots = options.host_volume_slots,
        .cell_capacity = options.cell_capacity,
        .report_phase_times = diagnostics && std::getenv("PHYSICELL_REPORT_PHASE_TIMES") != nullptr,
        .report_field_transfers = diagnostics && std::getenv("BIOFVM_REPORT_TRANSFERS") != nullptr,
        .report_state = diagnostics && std::getenv("PHYSICELL_REPORT_STATE") != nullptr,
    };
}

namespace
{
using clock = std::chrono::steady_clock;
using namespace BioFVM;

void apply_output_options(PhysiCell_Settings& settings, const Run_Options& options)
{
    settings.folder = options.output_directory.value_or(settings.folder);
    settings.enable_full_saves = options.snapshots.value_or(settings.enable_full_saves);
    if (settings.enable_full_saves && settings.full_save_interval <= 0)
        throw std::invalid_argument("Invalid simulation time, step, or snapshot interval");
}

struct Prepared_Model
{
    Signal_Behavior signals;
    Initial_Tissue tissue;
    Insertion_Schedule insertions;
};

using Model_Source = std::variant<std::string, std::span<const std::uint8_t>>;

struct Run_Model
{
    Microenvironment field;
    PhysiCell_Settings settings;
    Host_Random random;
    Cell_Definitions definitions;
    clock::time_point run_started{}, phase_start{};
    const Gpu_Runtime_Options runtime_options;
    const bool report_phases;

    explicit Run_Model(Gpu_Runtime_Options runtime)
        : runtime_options(std::move(runtime)), report_phases(runtime_options.report_phase_times)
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

    Prepared_Model prepare_model(const Model_Source& source, checkpoint::Inputs* inputs = nullptr)
    {
        run_started = phase_start = clock::now();
        if (const auto* buffer = std::get_if<std::span<const std::uint8_t>>(&source))
        {
            const FlatBuffer_Model input(*buffer);
            if (inputs) inputs->add_model(*buffer);
            return configure(input.object(), inputs);
        }
        const auto [filename, record] = model_location(std::get<std::string>(source));
        if (inputs) inputs->add(filename, record);
        Model_Config input(filename, record);
        input.resolve_input_paths(filename);
        return configure(input.object(), inputs);
    }

    Prepared_Model configure(const physicell_api::ModelT& authored, checkpoint::Inputs* inputs)
    {
        std::optional<physicell_api::ModelT> resolved;
        if (authored.native_names)
        {
            resolved.emplace(authored);
            lower_native_names(*resolved);
        }
        const auto& model = resolved ? *resolved : authored;
        const auto before_read = [inputs](const std::filesystem::path& input) {
            if (inputs)
                inputs->add(input);
        };
        configure_run(model, settings, field, random);
        auto tissue = configure_initial_tissue(model, settings.cells_per_type);
        // Preserve the checkpoint fingerprint's established input order.
        if (tissue.positions)
            before_read(*tissue.positions);
        if (field.options.initial_field_file)
            before_read(field.options.initial_field_file->path);

        finish_phase("configuration");
        initialize_microenvironment(field);
        if (const auto vessels = configure_tissue_biology(model, field, settings, before_read))
            field.options.vessels = prepare_vessel_exchange(
                field.mesh, field.options.fixed_faces, *vessels, settings.time_steps.diffusion);
        finish_phase("host_field");
        auto signals = configure_cell_model(model, field, definitions);
        setup_cell_rules(model.rules, signals, definitions, before_read);
        auto insertions = Insertion_Schedule::load(model.insertions, field, definitions, settings, inputs);
        finish_phase("cell_types");
        return {std::move(signals), std::move(tissue), std::move(insertions)};
    }
};
} // namespace

struct Simulation::State : Run_Model
{
    const Model_Source source;
    const Run_Options options;
    Run_Output output;
    checkpoint::Inputs inputs;
    std::unique_ptr<Resident_Population> cells;
    Insertion_Schedule insertions;
    double time = 0;
    clock::duration loop_time{};
    enum class Lifecycle { fresh, in_progress, active, failed, finished };
    Lifecycle lifecycle = Lifecycle::fresh;

    State(Model_Source model, const Run_Options& requested)
        : Run_Model(gpu_options(requested)), source(std::move(model)), options(requested)
    {
        if (options.checkpoint_interval.has_value() != options.checkpoint_path.has_value() ||
            (options.checkpoint_interval &&
             (!std::isfinite(*options.checkpoint_interval) || *options.checkpoint_interval <= 0)))
            throw std::invalid_argument("Supply a checkpoint path and a positive finite checkpoint interval together");
    }

    void start(checkpoint::Archive* resume = nullptr, const std::filesystem::path* manual_checkpoint = nullptr) try
    {
        if (lifecycle == Lifecycle::active)
            return;
        if (lifecycle != Lifecycle::fresh)
            throw std::logic_error("Simulation is closed");
        lifecycle = Lifecycle::in_progress;
        auto prepared = prepare_model(source, &inputs);
        apply_output_options(settings, options);
        if (options.checkpoint_path)
            output.check_checkpoint_path(*options.checkpoint_path, settings, options.output_directory.has_value());
        if (manual_checkpoint)
            output.check_checkpoint_path(*manual_checkpoint, settings, options.output_directory.has_value());
        insertions = std::move(prepared.insertions);
        output.start(settings, options);
        if (resume)
            transfer_clock(*resume);
        cells = std::make_unique<Resident_Population>(
            field, definitions, prepared.tissue, random, prepared.signals, settings, runtime_options,
            !resume && settings.enable_full_saves ? (std::filesystem::path(settings.folder) / snapshot_paths::initial).string() : "", time, options.snapshot_format,
            output.writer, insertions.requirements());
        if (resume)
        {
            cells->transfer_state(*resume);
            resume->finish();
            if (settings.enable_full_saves && options.snapshot_format == Snapshot_Format::legacy)
                write_snapshot_mesh(snapshot_paths::path((std::filesystem::path(settings.folder) / snapshot_paths::initial).string(),
                             snapshot_paths::File::mesh), field.mesh);
        }
        finish_phase("resident_start");
        lifecycle = Lifecycle::active;
    }
    catch (...)
    {
        if (lifecycle == Lifecycle::in_progress)
            lifecycle = Lifecycle::failed;
        throw;
    }

    void transfer_clock(checkpoint::Archive& archive)
    {
        archive.expect<std::uint32_t>(sizeof(BioFVM::real), "precision");
        archive.expect<std::uint32_t>(sizeof(BioFVM::cell_slot), "slot width");
        inputs.transfer(archive);
        auto seed = random.seed();
        archive.value(seed);
        if (archive.loading())
            random.set_seed(seed);
        archive.value(time);
        output.transfer_schedule(archive, options.checkpoint_interval.value_or(0));
        if (!std::isfinite(time) || time < 0)
            throw std::runtime_error("Invalid checkpoint simulation clock");
        insertions.transfer_cursor(archive, time, settings.time_steps.diffusion);
    }

    void save_checkpoint(const std::filesystem::path& destination)
    {
        output.check_checkpoint_path(destination, settings, options.output_directory.has_value());
        output.writer.finish();
        checkpoint::Archive archive(destination, checkpoint::Archive::Mode::write);
        transfer_clock(archive);
        cells->transfer_state(archive);
        archive.finish();
    }

    void step()
    {
        const auto dt = settings.time_steps.diffusion;
        if (!(time + dt > time))
            throw std::overflow_error("Diffusion step no longer advances the simulation clock");
        insertions.apply_due(*cells, time, dt, output);
        // The checkpointed diffusion clock identifies the next boundary.
        // All solutes in a withdrawal share a single population decision.
        if (!settings.plate_washes.empty())
        {
            const auto& washes = settings.plate_washes;
            const auto step = std::round(time / dt);
            const auto event = std::lower_bound(washes.begin(), washes.end(), step,
                [](const auto& wash, double at) { return wash.step < at; });
            if (event != washes.end() && event->step == step)
                output.write_wash(time, cells->wash(*event));
        }
        std::vector<BioFVM::Medium_Receipt> medium;
        const auto events = cells->advance(time, settings.track_lineage, settings.track_medium ? &medium : nullptr);
        if (!medium.empty()) output.write_medium(time, medium);
        time += dt;
        output.write_lineage(time, events);
        if (const auto snapshot = output.next_snapshot(settings, dt))
            output.save_snapshot(*cells, settings.folder, *snapshot, time);
        if (output.checkpoint_due(options.checkpoint_interval, dt))
            save_checkpoint(*options.checkpoint_path);
    }

    bool in_horizon() const
    {
        if (time <= settings.max_time)
            return true;
        // An accumulated clock can round just beyond a configured final dose.
        return insertions.due_at(time, settings.time_steps.diffusion);
    }

    void finish();
};

Simulation::Simulation(std::string path, const Run_Options& options)
    : state(std::make_unique<State>(std::move(path), options))
{
}

Simulation::Simulation(std::span<const std::uint8_t> buffer, const Run_Options& options)
    : state(std::make_unique<State>(buffer, options))
{
}

Simulation::~Simulation() = default;

double Simulation::time() const noexcept
{
    return state->time;
}

void Simulation::advance(double until) try
{
    if (!std::isfinite(until) || until < 0)
        throw std::invalid_argument("Advance time must be finite and nonnegative");
    auto& run = *state;
    run.start();
    run.lifecycle = State::Lifecycle::in_progress;
    const auto started = clock::now();
    while (run.time < until && run.in_horizon())
        run.step();
    BioFVM::gpu_finish_pending_work();
    run.loop_time += clock::now() - started;
    run.lifecycle = State::Lifecycle::active;
}
catch (...)
{
    if (state->lifecycle == State::Lifecycle::in_progress)
        state->lifecycle = State::Lifecycle::failed;
    throw;
}

void Simulation::checkpoint(const std::filesystem::path& path)
{
    state->start(nullptr, &path);
    state->save_checkpoint(path);
}

void Simulation::restore(const std::filesystem::path& path)
{
    if (state->lifecycle != State::Lifecycle::fresh)
        throw std::logic_error("Restore requires a fresh simulation");
    checkpoint::Archive archive(path, checkpoint::Archive::Mode::read);
    state->start(&archive);
}

void Simulation::State::finish() try
{
    using namespace BioFVM;
    start();
    lifecycle = Lifecycle::in_progress;
    const auto started = clock::now();
    // The configured horizon is inclusive, including the step at time zero.
    while (in_horizon())
        step();
    gpu_finish_pending_work();
    if (report_phases)
        std::clog << "Phase wall time final_state_from_start "
                  << std::chrono::duration<double>(clock::now() - run_started).count() << " s\n";
    if (settings.enable_full_saves)
        output.save_snapshot(*cells, settings.folder, std::string(snapshot_paths::final), time);
    const auto final_count = cells->cell_count();
    const auto telemetry = field_telemetry(cells->device_field());
    if (runtime_options.report_state)
        cells->report_state();
    if (report_phases)
        report_device_work(cells->device_field());
    if (settings.enable_full_saves)
    {
        // The host snapshot owns everything needed for the final write.
        // A standalone run can release its device storage now.
        if (options.release_device_before_output_drain)
        {
            const auto releasing = clock::now();
            cells->release_device_state();
            gpu_finish_pending_work();
            if (report_phases)
                std::clog << "Phase wall time cuda_shutdown "
                          << std::chrono::duration<double>(clock::now() - releasing).count() << " s\n";
        }
        const auto draining = clock::now();
        output.writer.finish();
        const auto drained = clock::now();
        std::cout << "Snapshot capture wall time: " << output.capture_seconds << " s\n"
                  << "Snapshot queue wait wall time: " << output.wait_seconds << " s\n"
                  << "Snapshot final drain wall time: " << std::chrono::duration<double>(drained - draining).count()
                  << " s\n";
    }
    cells.reset();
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
        write_run_summary((std::filesystem::path(settings.folder) / snapshot_paths::run_summary).string(),
                          {time, settings.time_units, final_count, elapsed.count(), settings.enable_full_saves});
    lifecycle = Lifecycle::finished;
}
catch (...)
{
    if (lifecycle == Lifecycle::in_progress)
        lifecycle = Lifecycle::failed;
    throw;
}

void Simulation::finish()
{
    state->finish();
}

static void complete(Simulation&& simulation, const Run_Options& options)
{
    if (options.resume_from)
        simulation.restore(*options.resume_from);
    simulation.finish();
}

void run_simulation(const std::string& path, const Run_Options& options)
{
    complete(Simulation(path, options), options);
}

void run_simulation(std::span<const std::uint8_t> buffer, const Run_Options& options)
{
    complete(Simulation(buffer, options), options);
}

static void validate_source(const Model_Source& source, const Run_Options& options)
{
    if (options.resume_from || options.checkpoint_path || options.checkpoint_interval)
        throw std::invalid_argument("Checkpoint and resume options require a simulation run");
    Run_Model model(gpu_options(options, false));
    const auto prepared = model.prepare_model(source);
#ifdef PHYSICELL_CAPTURE_PREPARED
    void capture_model(const PhysiCell_Settings&, const Microenvironment&, const Cell_Definitions&,
                       const Initial_Tissue&, unsigned int);
    void capture_batch(double, const std::vector<scheduled_cell>&, const std::vector<initial_measurement>&);
    capture_model(model.settings, model.field, model.definitions, prepared.tissue, model.random.seed());
    for (const auto& batch : prepared.insertions.prepared_batches())
        capture_batch(batch.step, batch.cells, batch.measurements);
#endif
    apply_output_options(model.settings, options);
    resident_diffusion_parameters(model.field, model.settings.time_steps.diffusion);
    validate_population(model.field, model.definitions, prepared.tissue, model.random, prepared.signals, model.settings,
                        model.runtime_options, options.snapshot_format, prepared.insertions.requirements());
}

void validate_model(std::span<const std::uint8_t> buffer)
{
    validate_source(buffer, {});
}

void validate_model(const std::string& path, const Run_Options& options)
{
    validate_source(path, options);
    std::cout << "Validated " << path << " (fp" << sizeof(BioFVM::real) * 8 << ")\n";
}

} // namespace PhysiCell
