#include "vascular_supply.h"
#include "mesh.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>

namespace BioFVM
{
std::vector<vessel_exchange> prepare_vessel_exchange(const Cartesian_Mesh& mesh,
    std::span<const Fixed_Field_Face> fixed_faces, const Vascular_Supply& supply, double dt)
{
    const auto& bounds = mesh.bounding_box;
    const std::array spacing{mesh.dx, mesh.dy, mesh.dz};
    const std::array dimensions{mesh.x_coordinates.size(), mesh.y_coordinates.size(), mesh.z_coordinates.size()};
    std::map<unsigned int, double> area;
    for (const auto& [start, end, radius] : supply.segments)
    {
        const std::array delta{end[0] - start[0], end[1] - start[1], end[2] - start[2]};
        const auto length = std::hypot(delta[0], delta[1], delta[2]);
        std::vector<double> cuts{0, 1};
        for (int axis = 0; axis < 3; ++axis)
        {
            if (delta[axis] == 0)
                continue;
            const auto lo = std::min(start[axis], start[axis] + delta[axis]);
            const auto hi = std::max(start[axis], start[axis] + delta[axis]);
            const auto first_voxel = std::max(0.0, std::floor((lo - bounds[axis]) / spacing[axis]));
            for (auto i = static_cast<std::size_t>(first_voxel) + 1; i < dimensions[axis]; ++i)
            {
                const auto plane = bounds[axis] + i * spacing[axis];
                if (plane >= hi)
                    break;
                cuts.push_back((plane - start[axis]) / delta[axis]);
            }
        }
        std::sort(cuts.begin(), cuts.end());
        for (std::size_t i = 1; i < cuts.size(); ++i)
        {
            if (cuts[i] - cuts[i - 1] < 1e-14)
                continue;
            const auto mid = (cuts[i] + cuts[i - 1]) * .5;
            const auto voxel = mesh.nearest_voxel_index(
                start[0] + mid * delta[0], start[1] + mid * delta[1], start[2] + mid * delta[2]);
            area[voxel] += 2 * std::numbers::pi * radius * length * (cuts[i] - cuts[i - 1]);
        }
    }

    std::vector<vessel_exchange> exchange;
    for (const auto& [substrate, blood, permeability] : supply.permeabilities)
        for (const auto& [voxel, surface] : area)
        {
            const std::array index{
                voxel % dimensions[0], voxel / dimensions[0] % dimensions[1], voxel / dimensions[0] / dimensions[1]};
            for (const auto& fixed : fixed_faces)
            {
                const auto face = static_cast<unsigned int>(fixed.face);
                if (fixed.substrate == substrate && index[face / 2] == (face % 2 ? dimensions[face / 2] - 1 : 0))
                    throw std::invalid_argument("Vessel exchange overlaps a fixed face for the same substrate");
            }
            const auto fraction = -std::expm1(-permeability * surface * dt / mesh.dV);
            if (!std::isfinite(surface) || !std::isfinite(fraction) || fraction <= 0)
                throw std::invalid_argument("Invalid vessel transfer coefficient");
            exchange.push_back({static_cast<std::size_t>(substrate) * mesh.voxel_count() + voxel,
                                blood, static_cast<real>(fraction)});
        }
    return exchange;
}
}
