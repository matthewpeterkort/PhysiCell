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
#include "config/settings.h"
#include "config/initial_tissue.h"
#include "config/model_setup.h"
#include "cuda/runtime.h"
#include "microenvironment/BioFVM_microenvironment.h"
#include "output/snapshot.h"
#include "resident_population.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <omp.h>

namespace PhysiCell {

void run_simulation(const std::string& path, const Run_Options& options)
{
    using namespace BioFVM;
    using clock = std::chrono::steady_clock;
    const bool report_phases = std::getenv("PHYSICELL_REPORT_PHASE_TIMES") != nullptr;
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
    field.use_resident_host_storage();
    PhysiCell_Settings settings;
    User_Parameters parameters;
    Cell_Definitions definitions;
    double time = 0.0;
    int snapshot_index = 0;
    auto cells = [&] {
        const Scoped_Cell_Definitions active_model(definitions);
        Config_File config(path);
        const auto model = config.root();
        configure_run(model, settings, parameters, field, options.output_directory, options.snapshots);
        if (settings.enable_full_saves || options.output_directory)
        {
            create_output_directory(settings.folder);
        }

        omp_set_num_threads(settings.omp_num_threads);
        finish_phase("configuration");
        initialize_microenvironment(field);
        finish_phase("host_field");
        definitions.add(field);
        configure_cell_model(model, settings, parameters, field);
        auto initial = configure_initial_tissue(model, parameters);
        finish_phase("cell_types");
        return Resident_Population(field, definitions, initial, settings,
            settings.enable_full_saves ? settings.folder + "/initial" : "", time);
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
    if (std::getenv("BIOFVM_REPORT_TRANSFERS"))
    {
        std::cout << "CUDA field uploads " << gpu_field_upload_count()
                  << ", downloads " << gpu_field_download_count()
                  << ", field bytes " << gpu_field_transfer_bytes() << '\n';
    }
    if (options.output_directory)
        write_run_summary(
            settings.folder + "/run.json",
            {time, settings.time_units, final_count, elapsed.count(), settings.enable_full_saves});
}

}
