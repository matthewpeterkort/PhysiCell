#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <omp.h>

#include "core/PhysiCell.h"
#include "modules/PhysiCell_standard_modules.h"

namespace
{
std::uint64_t mix(std::uint64_t value)
{
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

// Match the CUDA fixture's initialization draws at epoch zero.
double initial_draw(unsigned int seed, unsigned int slot, unsigned int axis)
{
    const auto seed_cell = (static_cast<std::uint64_t>(seed) << 32) | slot;
    const auto stream = mix(seed_cell + 0x9e3779b97f4a7c15ULL);
    const auto epoch = mix(0x632be59bd9b4e019ULL);
    const auto purpose = std::uint64_t{15} << 32;
    return static_cast<double>(mix(stream ^ epoch ^ purpose ^ axis) >> 11) *
        (1.0 / 9007199254740992.0);
}
}

int main(int argc, char** argv)
{
    using namespace PhysiCell;
    using clock = std::chrono::steady_clock;
    if (argc != 2 || !load_PhysiCell_config_file(argv[1]))
        return 1;

    const auto started = clock::now();
    omp_set_dynamic(0);
    omp_set_num_threads(PhysiCell_settings.omp_num_threads);
    int threads = 0;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }

    BioFVM::initialize_microenvironment();
    auto* container = create_cell_container_for_microenvironment(microenvironment, 30.0);
    initialize_default_cell_definition();
    cell_defaults.phenotype.secretion.sync_to_microenvironment(&microenvironment);
    initialize_cell_definitions_from_pugixml();
    build_cell_definitions_maps();
    setup_signal_behavior_dictionaries();
    setup_cell_rules();

    const auto& bounds = microenvironment.mesh.bounding_box;
    const auto per_type = parameters.ints("number_of_cells");
    const auto seed = static_cast<unsigned int>(std::stoul(
        physicell_config_root.child("options").child("random_seed").child_value()));
    unsigned int slot = 0;
    std::cout << std::setprecision(17);
    for (auto* definition : cell_definitions_by_index)
    {
        for (int n = 0; n < per_type; ++n, ++slot)
        {
            auto* cell = create_cell(*definition);
            double position[3];
            for (unsigned int axis = 0; axis < 3; ++axis)
                position[axis] = bounds[axis] +
                    (bounds[axis + 3] - bounds[axis]) * initial_draw(seed, slot, axis);
            cell->assign_position(position[0], position[1], position[2]);
            const auto z = 2.0 * initial_draw(seed, slot, 3) - 1.0;
            const auto angle = 6.283185307179586476925286766559 * initial_draw(seed, slot, 4);
            const auto radius = std::sqrt(1.0 - z * z);
            auto& orientation = cell->state.orientation;
            orientation[0] = radius * std::cos(angle);
            orientation[1] = radius * std::sin(angle);
            orientation[2] = z;
            if (n == 0 || n == per_type - 1)
                std::cout << "Seed sample " << slot << ' ' << cell->ID << ' ' << definition->name
                          << ' ' << position[0] << ' ' << position[1] << ' ' << position[2] << '\n';
        }
        std::cout << "Initialized " << slot << " cells\n" << std::flush;
    }
    const auto initial = all_cells->size();
    if (initial != static_cast<std::size_t>(per_type) * 3 || threads != PhysiCell_settings.omp_num_threads)
        return 2;
    std::cout << "Workload cells=" << initial << " voxels=" << microenvironment.number_of_voxels()
              << " substrates=" << microenvironment.number_of_densities() << " threads=" << threads
              << " dt=" << diffusion_dt << ',' << mechanics_dt << ',' << phenotype_dt << '\n';
    const auto loop_start = clock::now();
    std::cout << "Setup wall time: " << std::chrono::duration<double>(loop_start - started).count() << " s\n"
              << std::flush;

    auto& time = PhysiCell_globals.current_time;
    unsigned int steps = 0;
    while (time <= PhysiCell_settings.max_time)
    {
        microenvironment.simulate_diffusion_decay(diffusion_dt);
        container->update_all_cells(time);
        time += diffusion_dt;
        ++steps;
    }
    const auto elapsed = std::chrono::duration<double>(clock::now() - loop_start);
    std::cout << "Diffusion steps: " << steps << '\n'
              << "Simulated " << std::setprecision(6) << time << " min with " << all_cells->size() << " cells\n"
              << "Simulation wall time: " << elapsed.count() << " s\n";
    return steps == 12 && all_cells->size() == initial ? 0 : 3;
}
