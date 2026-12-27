#pragma once

#include "simulation/mechanics/voronoi/geometry.h"

#include <complex>
#include <limits>
#include <span>

namespace BioFVM::voronoi
{
using nematic_order = std::complex<double>;

inline nematic_order face_minus_arc(const edge& face, real radius)
{
    const std::complex<double> normal{face.n.x, face.n.y};
    const auto radial_order = [&](double s) {
        const std::complex<double> point{0.5 * face.distance, s};
        return point * point / std::norm(point);
    };
    const auto arc = nematic_order{0, -0.5 * radius} *
                     (radial_order(face.hi.s) - radial_order(face.lo.s));
    return normal * normal * (arc - double(face.hi.s - face.lo.s));
}

template<class Neighborhood>
nematic_order boundary_order(const Neighborhood& cells, std::size_t i, real radius, real perimeter)
{
    nematic_order total{};
    visit_edges(cells, i, radius, [&](std::size_t, const edge& face) {
        total += face_minus_arc(face, radius);
    });
    return total / double(perimeter);
}

inline nematic_order tangent_order(std::complex<double> normal)
{
    const auto length = std::abs(normal);
    return length > 0 ? -(normal / length) * normal : nematic_order{};
}

template<class Neighborhood>
vector paired_fiber_axis(const Neighborhood& cells, std::size_t i, const parameters& law, vector heading,
                         std::span<const shape> shapes, std::span<const nematic_order> order)
{
    const auto& g = law.basal_fibers.shape_guidance;
    auto local = order[i];
    boundary_normal normal;
    if (g.edge_weight) normal.add(shapes[i]);
    double area = shapes[i].area, weight = 1;
    cells.each(i, [&](std::size_t j, vector delta) {
        const auto w = neighborhood_weight(delta, law.radius_um);
        local += w * order[j];
        if (g.edge_weight) normal.add(shapes[j], w);
        area += w * shapes[j].area;
        weight += w;
        return true;
    });
    const double fraction = area_response(real(area / weight), g.half_area_um2, g.area_hill);
    const std::complex<double> motion{heading.x, heading.y};
    if (motion == std::complex<double>{}) return {};
    const auto unit = motion / std::abs(motion);
    const auto polarity = unit * unit;
    auto axis = (1 - fraction) * polarity + fraction * (local / weight);
    if (g.edge_weight) axis += double(g.edge_weight) * tangent_order(nematic_order{normal.x, normal.y} / weight);
    if (std::abs(axis) <= 8 * std::numeric_limits<real>::epsilon()) axis = polarity;
    const auto angle = 0.5 * std::arg(axis);
    return {real(std::cos(angle)), real(std::sin(angle))};
}
}
