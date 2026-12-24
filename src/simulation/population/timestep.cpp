#include "phases.h"
#include "simulation/population/lifecycle/commit.h"
#include "state.h"

#include <stdexcept>

namespace BioFVM
{
bool advance_resident_cells(gpu_resident_cells& p, double diffusion_dt, double phenotype_dt, double mechanics_dt, double time)
{
    p.projected_count = 0;
    if (p.field.column.layered()) p.spacing.dz = real(p.field.liquid.capture().depth_um() / p.field.p.nz);
    if (p.view.plate) advance_plate(p, diffusion_dt, time);
    advance_transport(p, diffusion_dt, !(phenotype_dt > 0.0 || mechanics_dt > 0.0));
    advance_intracellular_chemistry(p, diffusion_dt, time);
    ++p.diffusion_epoch;
    if (phenotype_dt > 0.0)
        advance_phenotype(p, phenotype_dt, time);
    if (mechanics_dt > 0.0)
        advance_mechanics(p, mechanics_dt);
    return phenotype_dt > 0 || mechanics_dt > 0 || p.view.extrusion || p.view.chemistry.forks || p.view.chemistry.apoptosis;
}

std::vector<lineage_event> drain_lineage_events(gpu_resident_cells& p)
{
    return p.lineage.drain();
}

cell_slot resident_cell_count(const gpu_resident_cells& population)
{
    resident_control state{};
    download_bytes(&state, population.control.data(), sizeof(state));
    if (state.position_error)
        throw std::overflow_error("Cell moved outside the fixed-point coordinate range. Use PRECISION=fp64.");
    if (state.ids_exhausted)
        throw std::runtime_error("Resident CUDA cell IDs exhausted");
    if (state.exhausted & invalid_division_probabilities)
        throw std::runtime_error("Asymmetric division probabilities from cell rules cannot be normalized");
    if (state.exhausted & invalid_chemistry_amount)
        throw std::overflow_error("Intracellular chemistry exceeded the selected numerical precision");
    if (state.exhausted & invalid_sheet_geometry)
        throw std::runtime_error("finite_voronoi requires distinct centers and finite shapes and forces");
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    return state.count;
}
} // namespace BioFVM
