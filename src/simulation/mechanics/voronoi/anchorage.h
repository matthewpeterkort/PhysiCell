#pragma once

#include "simulation/mechanics/voronoi/geometry.h"

namespace BioFVM::voronoi
{
// Evaluate the Hill response without raising a dimensional area to a power.
PC_HOST_DEVICE inline real area_response(real area, real half, real hill)
{
    const real ratio = pow(fmin(area, half) / fmax(area, half), hill);
    return (area < half ? ratio : real(1)) / (1 + ratio);
}

struct basal_anchorage
{
    real mean_area_um2;
    double drag_ratio;

    template<class Neighborhood, class Index, class Shapes>
    PC_HOST_DEVICE static basal_anchorage measure(const Neighborhood& cells, Index i,
                                                 const Shapes& shapes, const parameters& law)
    {
        const auto& a = law.anchorage;
        if (!a.half_area_um2) return {0, 1};
        const auto& cell = shapes[i];
        double total = cell.area, weight = 1;
        const auto reach = 2. * law.radius_um;
        cells.each(i, [&](Index j, vector delta) {
            // The compact kernel and its slope vanish at the pair search radius.
            const auto distance = fmax(0., 1. - dot(delta, delta) / (reach * reach));
            const auto w = distance * distance;
            total += w * shapes[j].area;
            weight += w;
            return true;
        });
        const auto local = real(total / weight);
        const auto compact = area_response(a.half_area_um2, local, a.area_hill);
        const auto exposed = cell.free_length / cell.perimeter;
        return {local, (1. + a.crowded_drag_ratio * compact) * (1. + a.edge_drag_ratio * exposed)};
    }
};
} // namespace BioFVM::voronoi
