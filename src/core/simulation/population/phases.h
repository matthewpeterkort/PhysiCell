#pragma once

#include "simulation/population/api.h"

namespace BioFVM
{

void advance_plate(gpu_resident_cells&, real dt, double time);
// Chemistry consumes the population and timestep for which transport was enqueued.
class transported_population
{
    friend transported_population advance_transport(gpu_resident_cells&, real, bool);
    transported_population(gpu_resident_cells& cells, real step) : population(cells), dt(step) {}

  public:
    transported_population(const transported_population&) = delete;
    transported_population(transported_population&&) = default;
    gpu_resident_cells& population;
    const real dt;
};

[[nodiscard]] transported_population advance_transport(gpu_resident_cells&, real diffusion_dt, bool reuse_inputs);
inline constexpr unsigned int invalid_chemistry_amount = 4u;
inline constexpr unsigned int invalid_sheet_geometry = 8u;
void advance_intracellular_chemistry(transported_population, double time);
void sample_sheet_signals(gpu_resident_cells&);
void advance_phenotype(gpu_resident_cells&, real phenotype_dt, real time);
void release_removed_cell_metabolites(gpu_resident_cells&);
void exchange_metabolites(gpu_resident_cells&, real diffusion_dt);
void advance_mechanics(gpu_resident_cells&, real mechanics_dt);
} // namespace BioFVM
