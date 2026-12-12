////////
// title: PhysiCell main
//
// language: C/C++
// date: 2015-2025
// license: BSD-3-Clause
// author: Paul Macklin
// modification: Elmar Bucher, Alexandre Bertin
// original source code: https://github.com/MathCancer/PhysiCell

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <omp.h>
#include "config/PhysiCell_settings.h"
#include "config/initial_tissue.h"
#include "simulation/PhysiCell_cell_container.h"
#include "simulation/model_setup.h"

using namespace BioFVM;
using namespace PhysiCell;

int main(int argc, char** argv)
{
    if (argc > 2)
    {
        std::cerr << "Usage: " << argv[0] << " [settings.yaml]\n";
        return 1;
    }

    try
    {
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
        const char* path = argc == 2 ? argv[1] : "config/PhysiCell_settings.yaml";
        microenvironment.use_resident_host_storage();
        const auto& settings = PhysiCell_settings;
        const auto tissue = [&] {
            Config_File config(path);
            const auto model = config.root();
            configure_run(model);
            if (!std::isfinite(diffusion_dt) || diffusion_dt <= 0 ||
                !std::isfinite(mechanics_dt) || mechanics_dt <= 0 ||
                !std::isfinite(phenotype_dt) || phenotype_dt <= 0 ||
                !std::isfinite(settings.max_time) || settings.max_time < 0 ||
                settings.omp_num_threads < 1 ||
                (settings.enable_full_saves &&
                 (!std::isfinite(settings.full_save_interval) || settings.full_save_interval <= 0)))
            {
                throw std::invalid_argument("Invalid simulation time, step, thread count, or snapshot interval");
            }

            if (settings.enable_full_saves)
            {
                create_output_directory(settings.folder);
            }

            omp_set_num_threads(settings.omp_num_threads);
            finish_phase("configuration");
            setup_microenvironment();
            finish_phase("host_field");
            create_cell_types(model);
            auto initial = configure_initial_tissue(model);
            finish_phase("cell_types");
            return initial;
        }();
        Cell_Container cells;
        auto& time = PhysiCell_globals.current_time;
        const auto save_snapshot = [&](const std::string& name) {
            cells.save_resident_snapshot(settings.folder + "/" + name, time);
        };
        cells.start_resident_cells(tissue,
            settings.enable_full_saves ? settings.folder + "/initial" : "", time);
        finish_phase("resident_start");

        const auto started = std::chrono::steady_clock::now();
        double until_snapshot = settings.full_save_interval;
        while (time <= settings.max_time)
        {
            cells.advance_diffusion_and_cells(time);
            time += diffusion_dt;

            if (settings.enable_full_saves)
            {
                until_snapshot -= diffusion_dt;
                if (until_snapshot < 0.5 * diffusion_dt)
                {
                    until_snapshot += settings.full_save_interval;
                    std::ostringstream name;
                    name << "output" << std::setw(8) << std::setfill('0')
                         << ++PhysiCell_globals.full_output_index;
                    save_snapshot(name.str());
                }
            }
        }

        gpu_finish_pending_work();
        if (settings.enable_full_saves)
            save_snapshot("final");
        std::cout << "Simulated " << time << ' ' << settings.time_units
                  << " with " << cells.simulation_cell_count() << " cells\n";
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
        std::cout << "Simulation wall time: " << elapsed.count() << " s\n";
        if (std::getenv("BIOFVM_REPORT_TRANSFERS"))
        {
            std::cout << "CUDA field uploads " << gpu_field_upload_count()
                      << ", downloads " << gpu_field_download_count()
                      << ", field bytes " << gpu_field_transfer_bytes() << '\n';
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
