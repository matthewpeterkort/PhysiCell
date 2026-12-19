#pragma once

#include "simulation/population.h"

namespace BioFVM
{
void advance_transport(gpu_resident_cells&, real diffusion_dt, bool reuse_inputs);
void advance_phenotype(gpu_resident_cells&, real phenotype_dt, real time);
void release_removed_cells(gpu_resident_cells&);
void advance_mechanics(gpu_resident_cells&, real mechanics_dt, bool phenotype_due);
} // namespace BioFVM
