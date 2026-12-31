#pragma once

#include "simulation/mechanics/voronoi/geometry.h"

namespace BioFVM::voronoi
{
// A centered, volume-equivalent nucleus cannot extend past the cell's
// bounding disk. Two overlapping nuclei are therefore within the sheet search.
PC_HOST_DEVICE inline real nuclear_radius(real volume, real radius)
{
    constexpr double sphere = 4.188790204786391;
    return volume > 0 ? fmin(radius, real(cbrt(double(volume) / sphere))) : real(0);
}

template<class Neighborhood, class Index>
PC_HOST_DEVICE vector nuclear_force(const Neighborhood& cells, Index i, const real* radii, real strength)
{
    vector force{};
    if (!radii || radii[i] == 0) return force;
    cells.each(i, [&](Index j, vector delta) {
        const auto contact = radii[i] + radii[j];
        const auto square = dot(delta, delta);
        if (radii[j] > 0 && square > 0 && square < contact * contact)
        {
            const auto distance = sqrt(square);
            const auto overlap = 1 - distance / contact;
            force = force + delta * (-strength * overlap * overlap / distance);
        }
        return true;
    });
    return force;
}
} // namespace BioFVM::voronoi
