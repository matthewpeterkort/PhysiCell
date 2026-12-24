#pragma once

#include "simulation/mechanics/voronoi/anchorage.h"

namespace BioFVM::voronoi
{
// The plate owns attachment and the time-dependent load capacity. Only a
// fraction is recruited by the current sheet area. No new history is stored.
struct basal_force_budget
{
    real recruitment, recruited_pN, edge_load_pN;

    PC_HOST_DEVICE static basal_force_budget recruit(const shape& cell, real capacity, const parameters& law)
    {
        const auto& f = law.basal_fibers;
        if (!f.half_area_um2) return {1, capacity, 0};
        const auto response = area_response(cell.area, f.half_area_um2, f.area_hill);
        const auto fraction = f.basal_fraction + (1 - f.basal_fraction) * response;
        const auto load = capacity * fraction;
        // Opposing arcs consume tension even if the normal integral vanishes.
        const auto edge = load * law.edge_propulsion_fraction * (cell.free_length / cell.perimeter);
        return {fraction, load, edge};
    }

    PC_HOST_DEVICE fiber_forces allocate(vector preferred, const parameters& law) const
    {
        const auto& f = law.basal_fibers;
        const real speed = hypot(preferred.x, preferred.y);
        const real available = fmax(real(0), recruited_pN - edge_load_pN);
        fiber_forces result{recruitment, edge_load_pN, {}, 0, available};
        if (speed > 0)
        {
            const real pull = fmin(law.drag_pN_min_per_um * speed, f.polar_fraction * available);
            result.crawl_pN = vector{preferred.x / speed, preferred.y / speed} * pull;
            const auto paired = available - pull;
            result.aligned_pN = paired * f.aligned_fraction * recruitment;
            result.isotropic_pN = paired - result.aligned_pN;
        }
        return result;
    }
};
} // namespace BioFVM::voronoi
