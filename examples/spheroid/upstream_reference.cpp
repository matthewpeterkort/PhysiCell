#include "core/PhysiCell.h"
#include "modules/PhysiCell_standard_modules.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <omp.h>

int main(int argc, char** argv)
{
    using namespace BioFVM;
    using namespace PhysiCell;
    if (argc != 2 || !load_PhysiCell_config_file(argv[1]))
        return 1;

    try
    {
        const auto& settings = PhysiCell_settings;
        omp_set_dynamic(0);
        omp_set_num_threads(settings.omp_num_threads);
        initialize_microenvironment();
        auto* cells = create_cell_container_for_microenvironment(microenvironment, 30.0);
        initialize_default_cell_definition();
        cell_defaults.functions.update_phenotype = nullptr;
        cell_defaults.phenotype.secretion.sync_to_microenvironment(&microenvironment);
        initialize_cell_definitions_from_pugixml();
        build_cell_definitions_maps();
        setup_signal_behavior_dictionaries();
        setup_cell_rules();
        if (!load_cells_from_pugixml() || all_cells->empty())
            throw std::runtime_error("The spheroid reference needs an initial cell CSV");

        set_save_biofvm_mesh_as_matlab(true);
        set_save_biofvm_data_as_matlab(true);
        set_save_biofvm_cell_data(true);
        set_save_biofvm_cell_data_as_custom_matlab(true);
        auto& time = PhysiCell_globals.current_time;
        const auto save = [&](const std::string& name) {
            save_PhysiCell_to_MultiCellDS_v2(settings.folder + "/" + name, microenvironment, time);
        };
        if (settings.enable_full_saves)
            save("initial");

        const auto started = std::chrono::steady_clock::now();
        double until_snapshot = settings.full_save_interval;
        unsigned int snapshot_index = 0;
        while (time <= settings.max_time)
        {
            microenvironment.simulate_diffusion_decay(diffusion_dt);
            cells->update_all_cells(time);
            time += diffusion_dt;
            if (settings.enable_full_saves)
            {
                until_snapshot -= diffusion_dt;
                if (until_snapshot < 0.5 * diffusion_dt)
                {
                    std::ostringstream name;
                    name << "output" << std::setw(8) << std::setfill('0') << ++snapshot_index;
                    save(name.str());
                    until_snapshot += settings.full_save_interval;
                }
            }
        }
        if (settings.enable_full_saves)
            save("final");
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
        std::cout << "Simulated " << time << " min with " << all_cells->size() << " cells\n"
                  << "Simulation wall time: " << elapsed.count() << " s\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
