#include "phases.h"
#include "lifecycle.h"
#include "state.h"

#include <stdexcept>

namespace BioFVM
{
void advance_resident_cells(gpu_resident_cells& p, double diffusion_dt, double phenotype_dt, double mechanics_dt, double time)
{
    p.projected_count = 0;
    advance_transport(p, diffusion_dt, !(phenotype_dt > 0.0 || mechanics_dt > 0.0));
    ++p.diffusion_epoch;
    if (phenotype_dt > 0.0)
        advance_phenotype(p, phenotype_dt, time);
    if (mechanics_dt > 0.0)
        advance_mechanics(p, mechanics_dt, phenotype_dt > 0.0);
}

std::vector<lineage_event> drain_lineage_events(gpu_resident_cells& p)
{
    unsigned long long count = 0;
    download_bytes(&count, p.lineage_event_count.data(), sizeof(count));
    if (count > p.lineage_events.capacity())
        throw std::runtime_error("Lineage event capacity exceeded");
    std::vector<lineage_event> events(count);
    if (count)
    {
        download_bytes(events.data(), p.lineage_events.data(), events.size() * sizeof(lineage_event));
        fill_bytes(p.lineage_event_count.data(), 0, sizeof(count));
        std::sort(events.begin(), events.end(), [](auto a, auto b) {
            if (a.kind != b.kind)
                return a.kind < b.kind;
            return a.kind == lineage_event_kind::division ? a.daughter < b.daughter : a.cell < b.cell;
        });
    }
    return events;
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
    if (state.exhausted)
        throw std::runtime_error("Resident CUDA slot or spring degree capacity exhausted");
    return state.count;
}
} // namespace BioFVM
