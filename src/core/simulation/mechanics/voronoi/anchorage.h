#pragma once

#include "simulation/mechanics/voronoi/geometry.h"

namespace BioFVM::voronoi
{
template<class Neighborhood, class Index, class Shapes>
PC_HOST_DEVICE real local_area(const Neighborhood& cells, Index i, const Shapes& shapes, real radius)
{
    double total = shapes[i].area, weight = 1;
    cells.each(i, [&](Index j, vector delta) {
        const auto w = neighborhood_weight(delta, radius);
        total += w * shapes[j].area;
        weight += w;
        return true;
    });
    return real(total / weight);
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
        const auto local = local_area(cells, i, shapes, law.radius_um);
        const auto compact = area_response(a.half_area_um2, local, a.area_hill);
        const auto exposed = free_edge_fraction(cell);
        return {local, (1. + a.crowded_drag_ratio * compact) * (1. + a.edge_drag_ratio * exposed)};
    }
};
} // namespace BioFVM::voronoi
