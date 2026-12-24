#include "simulation/mechanics/voronoi/dissipation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace BioFVM::voronoi
{
void dissipation_system::reserve(std::size_t capacity)
{
    // The graph of positive-length interfaces is planar. Store both
    // directions of every edge, allowing any individual cell degree.
    if (capacity > std::numeric_limits<std::size_t>::max() / 6)
        throw std::length_error("Sheet interface capacity overflows size_t");
    rows.reserve(capacity);
    edges.reserve(6 * capacity);
}

void dissipation_system::solve(std::size_t count)
{
    if (!count) return;
    const auto range = RowRange(ExecutionSpace{}, 0, count);
    auto* node = rows.data();
    const auto* edge = edges.data();

    // Identity plus a positive semidefinite graph operator. The identity
    // comes from substrate drag, so neither pins nor a rigid-mode fix are needed.
    double initial = 0;
    Kokkos::parallel_reduce("normal_drag_start", range, KOKKOS_LAMBDA(std::size_t i, double& sum) {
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
        Kokkos::parallel_reduce("normal_drag_product", range, KOKKOS_LAMBDA(std::size_t i, double& sum) {
            auto& row = node[i];
            row.product = row.apply(edge, node, false);
            sum += row.direction.dot(row.product);
        }, curvature);
        if (!(curvature > 0 && std::isfinite(curvature))) break;
        const auto alpha = norm / curvature;
        double next = 0;
        Kokkos::parallel_reduce("normal_drag_step", range, KOKKOS_LAMBDA(std::size_t i, double& sum) {
            auto& row = node[i];
            row.velocity = row.velocity + row.direction * alpha;
            row.residual = row.residual - row.product * alpha;
            sum += row.residual.dot(row.residual);
        }, next);
        const auto verify = next <= target;
        if (verify)
        {
            double actual = 0;
            Kokkos::parallel_reduce("normal_drag_residual", range, KOKKOS_LAMBDA(std::size_t i, double& sum) {
                auto& row = node[i];
                row.residual = row.drive - row.apply(edge, node, true);
                sum += row.residual.dot(row.residual);
            }, actual);
            if (actual <= target) return;
            next = actual;
        }
        if (!std::isfinite(next)) break;
        const auto beta = verify ? 0. : next / norm;
        Kokkos::parallel_for("normal_drag_direction", range, KOKKOS_LAMBDA(std::size_t i) {
            auto& row = node[i];
            row.direction = row.residual + row.direction * beta;
        });
        norm = next;
    }
    throw std::runtime_error("finite_voronoi normal drag failed the relative force balance check");
}
} // namespace BioFVM::voronoi
