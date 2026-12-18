#pragma once

#include "simulation/population.h"

namespace BioFVM
{
struct resident_profile_tables;
struct resident_seed;

void load_imports(gpu_resident_cells& p, const resident_population& initial,
                         std::span<const resident_seed> seeds_by_type, resident_profile_tables& profiles);
void generate_population(gpu_resident_cells& p, cell_slot count, cell_slot per_type,
                                std::span<const resident_seed> seeds_by_type);
} // namespace BioFVM
