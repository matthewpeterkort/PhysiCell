#pragma once

#include "simulation/mechanics/voronoi/geometry.h"
#include "simulation/cell/types.h"
#include "simulation/precision.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace BioFVM::voronoi
{
// The implicit drag solve uses double precision even with fixed-point positions.
// No velocity guesses, residuals or contact indices survive a mechanics step.
struct planar_rate
{
    double x{}, y{};

    PC_HOST_DEVICE planar_rate operator+(planar_rate b) const { return {x + b.x, y + b.y}; }
    PC_HOST_DEVICE planar_rate operator-(planar_rate b) const { return {x - b.x, y - b.y}; }
    PC_HOST_DEVICE planar_rate operator*(double b) const { return {b * x, b * y}; }
    PC_HOST_DEVICE double dot(planar_rate b) const { return x * b.x + y * b.y; }
};

struct dissipative_link
{
    cell_slot neighbor;
    double xx, xy, yy;

    PC_HOST_DEVICE static dissipative_link across(cell_slot neighbor, const edge& face, double scale)
    {
        const double weight = scale * (face.hi.s - face.lo.s) / face.distance;
        const double x = face.n.x, y = face.n.y;
        return {neighbor, weight*x*x, weight*x*y, weight*y*y};
    }

    PC_HOST_DEVICE planar_rate resistance(planar_rate relative) const
    {
        return {xx * relative.x + xy * relative.y, xy * relative.x + yy * relative.y};
    }
};

struct dissipation_row
{
    std::size_t begin, end;
    double relative_drag;
    planar_rate drive, velocity, residual, direction, product;

    PC_HOST_DEVICE planar_rate apply(const dissipative_link* links, const dissipation_row* rows,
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

// Both the advancing device rows and a captured frame solve the same system.
// The latter has no resident slots or device context.
template<class Execution>
void solve_balance(std::size_t count, dissipation_row* node, const dissipative_link* edge, Execution execution)
{
    if (!count) return;
    // Positive substrate drag on the diagonal plus a semidefinite graph operator.
    double initial = 0;
    execution.reduce("normal_drag_start", [=] PC_HOST_DEVICE (std::size_t i, double& sum) {
        auto& row = node[i];
        row.velocity = {};
        row.direction = row.residual = row.drive;
        sum += row.drive.dot(row.drive);
    }, initial);
    if (initial == 0) return;
    if (!std::isfinite(initial))
        throw std::runtime_error("Non-finite finite_voronoi velocity before normal drag");
    const auto tolerance = sizeof(real) == 4 ? 1e-7 : 1e-11;
    const auto target = initial * (tolerance * tolerance);
    auto norm = initial;
    // Two unknowns per cell. Allow a second pass for lost conjugacy in
    // finite precision. A true residual is required before accepting a step.
    for (std::size_t step = 0; step < std::max<std::size_t>(32, 4 * count); ++step)
    {
        double curvature = 0;
        execution.reduce("normal_drag_product", [=] PC_HOST_DEVICE (std::size_t i, double& sum) {
            auto& row = node[i];
            row.product = row.apply(edge, node, false);
            sum += row.direction.dot(row.product);
        }, curvature);
        if (!(curvature > 0 && std::isfinite(curvature))) break;
        const auto alpha = norm / curvature;
        double next = 0;
        execution.reduce("normal_drag_step", [=] PC_HOST_DEVICE (std::size_t i, double& sum) {
            auto& row = node[i];
            row.velocity = row.velocity + row.direction * alpha;
            row.residual = row.residual - row.product * alpha;
            sum += row.residual.dot(row.residual);
        }, next);
        const auto verify = next <= target;
        if (verify)
        {
            double actual = 0;
            execution.reduce("normal_drag_residual", [=] PC_HOST_DEVICE (std::size_t i, double& sum) {
                auto& row = node[i];
                row.residual = row.drive - row.apply(edge, node, true);
                sum += row.residual.dot(row.residual);
            }, actual);
            if (actual <= target) return;
            next = actual;
        }
        if (!std::isfinite(next)) break;
        const auto beta = verify ? 0. : next / norm;
        execution.each("normal_drag_direction", [=] PC_HOST_DEVICE (std::size_t i) {
            auto& row = node[i];
            row.direction = row.residual + row.direction * beta;
        });
        norm = next;
    }
    throw std::runtime_error("finite_voronoi normal drag failed the relative force balance check");
}
} // namespace BioFVM::voronoi
