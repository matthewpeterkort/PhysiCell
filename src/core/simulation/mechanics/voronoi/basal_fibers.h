#pragma once

#include "simulation/mechanics/voronoi/anchorage.h"

namespace BioFVM::voronoi
{
// The plate owns attachment and the time-dependent load capacity. Only a
// fraction is recruited by the current sheet area. No new history is stored.
struct basal_force_budget
{
    real recruitment, recruited_pN, edge_load_pN;
    vector edge_drive_pN;

    PC_HOST_DEVICE static basal_force_budget recruit(const shape& cell, real capacity, real footprint_area,
                                                      const parameters& law)
    {
        const auto& f = law.basal_fibers;
        const auto fraction = f.half_area_um2
            ? f.basal_fraction + (1 - f.basal_fraction) * area_response(cell.area, f.half_area_um2, f.area_hill)
            : real(1);
        const auto load = capacity * fraction;
        if (!f.edge_band_um && !f.edge_force_limit_pN_per_um)
        {
            const auto edge = f.half_area_um2
                ? load * law.edge_propulsion_fraction * free_edge_fraction(cell)
                : real(0);
            return {fraction, load, edge, edge_propulsion(cell, load, law)};
        }

        if (cell.free_length <= 0 || load <= 0 || (f.edge_band_um && footprint_area <= 0))
            return {fraction, load, 0, {}};
        const auto share = f.edge_band_um ? fmin(real(1), f.edge_band_um * cell.free_length / footprint_area)
                                          : free_edge_fraction(cell);
        real edge = load * law.edge_propulsion_fraction * share;
        if (f.edge_force_limit_pN_per_um)
            edge = fmin(edge, f.edge_force_limit_pN_per_um * cell.free_length);
        const auto normal = cell.exposed_normal_um;
        const auto length = sqrt(dot(normal, normal));
        return {fraction, load, edge, normal * (edge / fmax(cell.free_length, length))};
    }

    PC_HOST_DEVICE fiber_forces allocate(vector preferred, const parameters& law, real alignment = 0) const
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
            if (alignment > 0)
                result.aligned_pN = fmin(paired, result.aligned_pN + alignment * (paired - result.aligned_pN));
            result.isotropic_pN = paired - result.aligned_pN;
        }
        return result;
    }
};
} // namespace BioFVM::voronoi
