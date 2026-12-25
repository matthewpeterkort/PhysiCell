#pragma once

#include "simulation/population/setup_data.h"
#include "simulation/population/api.h"

namespace BioFVM
{
struct resident_profile_tables;
struct resident_seed;

void load_imports(gpu_resident_cells& p, const Population_Setup& initial,
                         std::span<const resident_seed> seeds_by_type, resident_profile_tables& profiles);
void generate_population(gpu_resident_cells& p, cell_slot count, cell_slot per_type,
                                std::span<const resident_seed> seeds_by_type);
} // namespace BioFVM
