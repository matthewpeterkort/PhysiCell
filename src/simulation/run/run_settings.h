#pragma once

#include "io/snapshot/flux_projection.h"
#include "simulation/mechanics/plate/parameters.h"
#include "simulation/mechanics/voronoi/parameters.h"
#include <vector>

#include <cstddef>
#include <optional>
#include <string>

namespace PhysiCell
{
struct Gpu_Runtime_Options
{
    unsigned int devices = 1;
    bool host_columns = false;
    std::size_t host_volume_slots = 0;
    std::optional<std::size_t> cell_capacity;
    bool report_phase_times = false;
    bool report_field_transfers = false;
    bool report_state = false;
};

struct Time_Steps
{
    double diffusion = 0.01;
    double mechanics = 0.1;
    double phenotype = 6.0;
};

struct PhysiCell_Settings
{
    double max_time = 60 * 24 * 45;
    Time_Steps time_steps;
    std::string time_units = "min";
    std::string space_units = "micron";
    std::string folder = ".";
    double full_save_interval = 60;
    bool track_lineage = false;
    bool track_medium = false;
    bool dynamic_fill = false;
    bool spatial_fill = false;
    BioFVM::plate_surface surface{};
    BioFVM::voronoi::parameters sheet{};
    std::vector<BioFVM::plate_wash> plate_washes;
    bool enable_full_saves = false;
    Flux_Columns flux_columns;
    bool disable_automated_spring_adhesions = false;
    unsigned int gpu_mechanics_bin_width = 10;
    std::optional<unsigned int> gpu_spring_degree;
    std::size_t cells_per_type = 0;
};
}
