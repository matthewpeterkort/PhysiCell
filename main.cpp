////////
// title: PhyiCell/main.cpp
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
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <omp.h>
#include "custom_modules/custom.h"

using namespace BioFVM;
using namespace PhysiCell;

int main(int argc, char** argv)
{
    if (argc > 2)
    {
        std::cerr << "Usage: " << argv[0] << " [settings.xml]\n";
        return 1;
    }

    try
    {
        const char* config = argc == 2 ? argv[1] : "config/PhysiCell_settings.xml";
        const auto* resident = std::getenv("PHYSICELL_GPU_RESIDENT");
        const bool use_resident_cuda = resident && std::strcmp(resident, "1") == 0;
        if (use_resident_cuda && gpu_backend_is_cuda())
        {
            microenvironment.defer_host_gradient_storage();
            microenvironment.mesh.skip_neighbor_lists();
        }
        if (!load_PhysiCell_config_file(config))
            return 1;

        const auto& settings = PhysiCell_settings;
        if (!std::isfinite(diffusion_dt) || diffusion_dt <= 0 ||
            !std::isfinite(mechanics_dt) || mechanics_dt <= 0 ||
            !std::isfinite(phenotype_dt) || phenotype_dt <= 0 ||
            !std::isfinite(settings.max_time) || settings.max_time < 0 ||
            settings.omp_num_threads < 1 ||
            (settings.enable_full_saves &&
             (!std::isfinite(settings.full_save_interval) || settings.full_save_interval <= 0)))
        {
            std::cerr << "Invalid simulation time, step, thread count, or snapshot interval\n";
            return 1;
        }

        if (settings.enable_full_saves)
        {
            create_output_directory(settings.folder);
        }

        omp_set_num_threads(settings.omp_num_threads);
        setup_microenvironment();
        Cell_Container cells;
        const auto& bounds = microenvironment.mesh.bounding_box;
        cells.initialize(bounds[0], bounds[3], bounds[1], bounds[4], bounds[2], bounds[5], 30.0);
        microenvironment.agent_container = &cells;
        create_cell_types();
        setup_tissue();
        auto& time = PhysiCell_globals.current_time;
        const auto save_snapshot = [&](const std::string& name) {
            cells.prepare_resident_snapshot();
            save_PhysiCell_to_MultiCellDS_v2(settings.folder + "/" + name, microenvironment, time);
        };
        if (settings.enable_full_saves)
            save_snapshot("initial");
        if (use_resident_cuda)
            cells.start_resident_cells();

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

        if (gpu_field_upload_count())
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
                      << ", field bytes " << gpu_field_transfer_bytes()
                      << ", secretion batch bytes " << gpu_secretion_transfer_bytes()
                      << ", secretion layout rebuilds " << gpu_secretion_layout_rebuild_count()
                      << ", secretion layout patches " << gpu_secretion_layout_patch_count()
                      << ", secretion layouts built from resident motion " << gpu_secretion_motion_rebuild_count()
                      << ", gradient bytes " << gpu_gradient_transfer_bytes()
                      << ", gradient snapshot downloads " << gpu_gradient_snapshot_download_count() << '\n';
            std::cout << "CUDA motility updates " << gpu_motility_update_count()
                      << ", motility batch bytes " << gpu_motility_transfer_bytes() << '\n';
            std::cout << "CUDA position updates " << gpu_motion_update_count()
                      << ", motion batch bytes " << gpu_motion_transfer_bytes() << '\n';
            std::cout << "CUDA shared motion updates " << gpu_shared_motion_update_count()
                      << ", shared motion batch bytes " << gpu_shared_motion_transfer_bytes()
                      << ", changed cells integrated on CPU " << cells.shared_motion_cpu_updates << '\n';
            std::cout << "CUDA pair force evaluations " << gpu_pair_force_count()
                      << ", pair force batch bytes " << gpu_pair_force_transfer_bytes() << '\n';
            std::cout << "CUDA density rule evaluations " << gpu_rule_evaluation_count()
                      << ", density rule batch bytes " << gpu_rule_transfer_bytes() << '\n';
            std::cout << "CUDA spring batch bytes " << gpu_spring_transfer_bytes()
                      << ", interaction batch bytes " << gpu_interaction_transfer_bytes()
                      << ", phenotype batch bytes " << gpu_phenotype_transfer_bytes()
                      << ", lifecycle batch bytes " << gpu_lifecycle_transfer_bytes() << '\n';
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
