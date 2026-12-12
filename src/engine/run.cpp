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

#include "cell_model/PhysiCell_cell.h"
#include "cell_model/PhysiCell_signal_behavior.h"
#include "config/settings.h"
#include "config/initial_tissue.h"
#include "config/model_setup.h"
#include "cuda/runtime.h"
#include "microenvironment/BioFVM_microenvironment.h"
#include "output/snapshot.h"
#include "resident_population.h"

#include <chrono>
#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace PhysiCell {

Gpu_Runtime_Options read_gpu_runtime_options()
{
    Gpu_Runtime_Options options;
    options.report_phase_times = std::getenv("PHYSICELL_REPORT_PHASE_TIMES") != nullptr;
    options.report_field_transfers = std::getenv("BIOFVM_REPORT_TRANSFERS") != nullptr;

    const auto parse_integer = [](const char* name) -> std::optional<unsigned int> {
        const auto* text = std::getenv(name);
        if (!text)
            return std::nullopt;
        unsigned int value{};
        const auto end = text + std::char_traits<char>::length(text);
        const auto [parsed, error] = std::from_chars(text, end, value);
        if (error != std::errc{} || parsed != end || value == 0)
            throw std::invalid_argument(std::string("Invalid ") + name);
        return value;
    };

    if (const auto capacity = parse_integer("PHYSICELL_GPU_CELL_CAPACITY"))
        options.cell_capacity = *capacity;
    if (const auto degree = parse_integer("PHYSICELL_GPU_SPRING_DEGREE"))
        options.spring_degree = *degree;

    if (const auto* width = std::getenv("PHYSICELL_GPU_MECHANICS_BIN_WIDTH"))
    {
        const std::string_view value(width);
        if (value != "10" && value != "15" && value != "30")
            throw std::invalid_argument("PHYSICELL_GPU_MECHANICS_BIN_WIDTH must be 10, 15, or 30");
        options.mechanics_bin_width = value == "10" ? 10u : value == "15" ? 15u : 30u;
    }

    if (const auto* work = std::getenv("PHYSICELL_GPU_MECHANICS_WORK"))
    {
        const std::string_view value(work);
        if (value == "dense")
            options.mechanics_work = Mechanics_Work_Mode::dense;
        else if (value == "spatial")
            options.mechanics_work = Mechanics_Work_Mode::spatial;
        else if (value == "slab")
            options.mechanics_work = Mechanics_Work_Mode::slab;
        else
            throw std::invalid_argument("PHYSICELL_GPU_MECHANICS_WORK must be dense, spatial, or slab");
    }
    return options;
}

void run_simulation(const std::string& path, const Run_Options& options)
{
    using namespace BioFVM;
    using clock = std::chrono::steady_clock;
    const auto runtime_options = read_gpu_runtime_options();
    const bool report_phases = runtime_options.report_phase_times;
    auto phase_start = clock::now();
    const auto finish_phase = [&](const char* name) {
        if (!report_phases)
            return;
        const auto now = clock::now();
        std::clog << "Phase wall time " << name << ' '
                  << std::chrono::duration<double>(now - phase_start).count() << " s\n";
        phase_start = now;
    };
    Microenvironment field;
    PhysiCell_Settings settings;
    User_Parameters parameters;
    Host_Random random;
    Cell_Definitions definitions;
    double time = 0.0;
    int snapshot_index = 0;
    auto cells = [&] {
        struct Prepared_Model
        {
            Signal_Behavior signals;
            Initial_Tissue tissue;
        };

        const auto prepare_model = [&] {
            Config_File config(path);
            const auto model = config.root();
            configure_run(model, settings, parameters, field, random, options.output_directory, options.snapshots);
            if (settings.enable_full_saves || options.output_directory)
                create_output_directory(settings.folder);

            finish_phase("configuration");
            initialize_microenvironment(field);
            finish_phase("host_field");
            Prepared_Model prepared{
                configure_cell_model(model, settings, parameters, field, definitions, random),
                configure_initial_tissue(model, parameters)
            };
            finish_phase("cell_types");
            return prepared;
        };

        const auto prepared = prepare_model();
        return Resident_Population(field, definitions, prepared.tissue, random, prepared.signals, settings,
            runtime_options, settings.enable_full_saves ? settings.folder + "/initial" : "", time);
    }();
    const auto save_snapshot = [&](const std::string& name) {
        cells.write_snapshot(settings.folder + "/" + name, time);
    };
    finish_phase("resident_start");

    const auto started = std::chrono::steady_clock::now();
    double until_snapshot = settings.full_save_interval;
    while (time <= settings.max_time)
    {
        cells.advance(time);
        time += settings.time_steps.diffusion;

        if (settings.enable_full_saves)
        {
            until_snapshot -= settings.time_steps.diffusion;
            if (until_snapshot < 0.5 * settings.time_steps.diffusion)
            {
                until_snapshot += settings.full_save_interval;
                std::ostringstream name;
                name << "output" << std::setw(8) << std::setfill('0')
                     << ++snapshot_index;
                save_snapshot(name.str());
            }
        }
    }

    gpu_finish_pending_work();
    if (settings.enable_full_saves)
        save_snapshot("final");
    std::cout << "Simulated " << time << ' ' << settings.time_units << " with ";
    const auto final_count = cells.cell_count();
    std::cout << final_count << " cells\n";
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
    std::cout << "Simulation wall time: " << elapsed.count() << " s\n";
    if (runtime_options.report_field_transfers)
    {
        const auto& telemetry = gpu_field_telemetry(field.device_field());
        std::cout << "CUDA field uploads " << telemetry.uploads
                  << ", downloads " << telemetry.downloads
                  << ", field bytes " << telemetry.field_bytes << '\n';
    }
    if (options.output_directory)
        write_run_summary(
            settings.folder + "/run.json",
            {time, settings.time_units, final_count, elapsed.count(), settings.enable_full_saves});
}

}
