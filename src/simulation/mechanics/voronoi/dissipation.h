#pragma once

#include "gpu/device_buffer.h"
#include "simulation/cell/types.h"
#include "simulation/precision.h"

#include <cstddef>

namespace BioFVM::voronoi
{
// The implicit drag solve uses double precision even with fixed-point positions.
// No velocity guesses, residuals or contact indices survive a mechanics step.
struct planar_rate
{
    double x{}, y{};

    KOKKOS_FUNCTION planar_rate operator+(planar_rate b) const { return {x + b.x, y + b.y}; }
    KOKKOS_FUNCTION planar_rate operator-(planar_rate b) const { return {x - b.x, y - b.y}; }
    KOKKOS_FUNCTION planar_rate operator*(double b) const { return {b * x, b * y}; }
    KOKKOS_FUNCTION double dot(planar_rate b) const { return x * b.x + y * b.y; }
};

struct dissipative_link
{
    cell_slot neighbor;
    double xx, xy, yy;

    KOKKOS_FUNCTION planar_rate resistance(planar_rate relative) const
    {
        return {xx * relative.x + xy * relative.y, xy * relative.x + yy * relative.y};
    }
};

struct dissipation_row
{
    std::size_t begin, end;
    double relative_drag;
    planar_rate drive, velocity, residual, direction, product;

    KOKKOS_FUNCTION planar_rate apply(const dissipative_link* links, const dissipation_row* rows,
                                      bool solution) const
    {
        const auto v = solution ? velocity : direction;
        auto result = v * relative_drag;
        for (auto k = begin; k < end; ++k)
        {
            const auto& link = links[k];
            const auto& other = rows[link.neighbor];
            const auto u = solution ? other.velocity : other.direction;
            result = result + link.resistance(v - u);
        }
        return result;
    }
};

class dissipation_system
{
    device_buffer<dissipation_row> rows;
    device_buffer<dissipative_link> edges;

public:
    void reserve(std::size_t capacity);
    dissipation_row* nodes() { return rows.data(); }
    dissipative_link* links() { return edges.data(); }
    std::size_t link_capacity() const { return edges.capacity(); }
    void solve(std::size_t count);
};
} // namespace BioFVM::voronoi
