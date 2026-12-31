#pragma once

#include "simulation/mechanics/plate/parameters.h"
#include "simulation/mechanics/voronoi/parameters.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM::voronoi
{
struct traction_axis
{
    double x{}, y{};

    static traction_axis along(vector direction)
    {
        const auto length = std::hypot(double(direction.x), double(direction.y));
        return length > 0 ? traction_axis{direction.x / length, direction.y / length} : traction_axis{};
    }

    template<class Neighborhood>
    double symmetric_reach(const Neighborhood& cells, std::size_t i, real radius) const
    {
        double reach = radius;
        cells.each(i, [&](std::size_t, vector delta) {
            const auto projection = std::abs(x * delta.x + y * delta.y);
            if (projection > 0)
            {
                const auto square = double(delta.x) * delta.x + double(delta.y) * delta.y;
                reach = std::min(reach, square / (2 * projection));
            }
            return true;
        });
        return reach;
    }
};

struct traction_pair
{
    std::array<real, 4> offsets_um{}, forces_pN{};
};

struct traction_support
{
    double dx, dy;
    const coating_disk& disk;

    traction_pair place(traction_axis axis, double reach, double load) const
    {
        double low = -reach, high = reach;
        if (disk.radius_um > 0 && disk.exterior_fraction == 0)
        {
            const auto transverse = std::abs(dx * axis.y - dy * axis.x);
            if (transverse >= disk.radius_um) return {};
            const auto center = -(dx * axis.x + dy * axis.y);
            const auto half = std::sqrt((disk.radius_um - transverse) * (disk.radius_um + transverse));
            low = std::max(low, center - half);
            high = std::min(high, center + half);
        }
        if (high <= low) return {};
        const auto fx = real(0.5 * load * axis.x), fy = real(0.5 * load * axis.y);
        return {{real(low * axis.x), real(low * axis.y), real(high * axis.x), real(high * axis.y)},
                {fx, fy, -fx, -fy}};
    }
};

class traction_site_rows
{
    std::vector<traction_pair> sites;
    std::vector<traction_axis> axes;
    std::size_t stride{};
    real fraction{};

public:
    void reset(traction_site_parameters settings, std::size_t count)
    {
        const auto n = settings.isotropic_pairs;
        stride = n ? 1 + n : 0;
        if (stride && count > sites.max_size() / stride)
            throw std::length_error("Traction site snapshot is too large");
        sites.assign(count * stride, {});
        fraction = settings.reach_fraction;
        axes.resize(n);
        for (std::size_t j = 0; j < n; ++j)
        {
            const auto angle = std::numbers::pi * double(j) / n;
            axes[j] = {std::cos(angle), std::sin(angle)};
        }
    }

    int width() const { return int(4 * stride); }
    real offset(std::size_t row, std::size_t k) const { return sites[row * stride + k / 4].offsets_um[k % 4]; }
    real force(std::size_t row, std::size_t k) const { return sites[row * stride + k / 4].forces_pN[k % 4]; }

    template<class Neighborhood>
    void measure(const Neighborhood& cells, std::size_t i, real radius, const traction_support& support,
                 vector direction, const fiber_forces& load)
    {
        auto row = std::span(sites).subspan(i * stride, stride);
        const auto pair = [&](traction_axis axis, double magnitude) {
            const auto reach = axis.symmetric_reach(cells, i, radius) * fraction;
            return support.place(axis, reach, magnitude);
        };
        if (load.aligned_pN > 0) row.front() = pair(traction_axis::along(direction), load.aligned_pN);
        if (load.isotropic_pN > 0)
        {
            const auto share = double(load.isotropic_pN) / axes.size();
            for (std::size_t j = 0; j < axes.size(); ++j) row[j + 1] = pair(axes[j], share);
        }
    }
};
}
