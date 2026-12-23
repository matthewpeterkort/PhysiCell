#pragma once

#include "simulation/population/api.h"

namespace BioFVM
{
namespace extensions { struct Plan; }

void configure_resident_extensions(gpu_resident_cells&, const extensions::Plan&);
void advance_plate(gpu_resident_cells&, real dt, double time);
void advance_transport(gpu_resident_cells&, real diffusion_dt, bool reuse_inputs);
inline constexpr unsigned int invalid_chemistry_amount = 4u;
void advance_intracellular_chemistry(gpu_resident_cells&, real diffusion_dt, double time);
void advance_phenotype(gpu_resident_cells&, real phenotype_dt, real time);
void release_removed_cell_metabolites(gpu_resident_cells&);
void exchange_metabolites(gpu_resident_cells&, real diffusion_dt);
void advance_mechanics(gpu_resident_cells&, real mechanics_dt, bool phenotype_due);
} // namespace BioFVM
