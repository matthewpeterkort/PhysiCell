#pragma once

#include "gpu/host_device.h"
#include "simulation/mechanics/voronoi/parameters.h"

#include <cmath>

namespace BioFVM::voronoi
{
PC_HOST_DEVICE inline real dot(vector a, vector b) { return a.x * b.x + a.y * b.y; }
PC_HOST_DEVICE inline vector operator*(vector a, real b) { return {a.x * b, a.y * b}; }
PC_HOST_DEVICE inline vector operator+(vector a, vector b) { return {a.x + b.x, a.y + b.y}; }

// Coordinates on a bisector: x = n*d/2 + t*s in the cell's own frame.
// If another center bounds the edge, store it in this same (n,t) basis.
struct endpoint
{
    real s;
    real normal{}, tangent{};

    PC_HOST_DEVICE real turning_factor(real distance, real radius, bool opposite) const
    {
        if (tangent == 0)
            return fabs(s) / (radius + distance / 2);
        const auto a = opposite ? distance - normal : normal;
        const auto b = fabs(tangent);
        const auto magnitude = sqrt(a * a + b * b);
        return a >= 0 ? b / (magnitude + a) : (magnitude - a) / b;
    }
};

struct edge
{
    vector n, t;
    real distance;
    endpoint lo, hi;

    PC_HOST_DEVICE edge(vector delta, real radius)
    {
        distance = sqrt(dot(delta, delta));
        n = delta * (real(1) / distance);
        t = {-n.y, n.x};
        const real bound = sqrt(fmax(real(0), radius * radius - distance * distance / 4));
        lo = {-bound};
        hi = {bound};
    }

    PC_HOST_DEVICE bool clip(vector other)
    {
        const auto a = dot(n, other);
        const auto b = dot(t, other);
        const auto rhs = (dot(other, other) - distance * a) / 2;
        if (b > 0 && b * hi.s > rhs)
            hi = {rhs / b, a, b};
        else if (b < 0 && b * lo.s > rhs)
            lo = {rhs / b, a, b};
        else if (b == 0 && rhs < 0)
            return false;
        return hi.s > lo.s;
    }

    PC_HOST_DEVICE void measure(shape& cell, real radius) const
    {
        const auto length = hi.s - lo.s;
        const auto angle = atan2(hi.s, distance / 2) - atan2(lo.s, distance / 2);
        cell.free_length -= radius * angle;
        cell.perimeter += length;
        cell.area += distance * length / 4;
        // The integral of the normal over a closed boundary is zero.
        // The free arc integral is the negative of the shared edge sum.
        cell.exposed_normal_um = cell.exposed_normal_um + n * -length;
        ++cell.contacts;
    }

    // A moving bisector changes area by the integral of normal displacement.
    // The perimeter derivative at each end is that displacement times tan(turn/2).
    PC_HOST_DEVICE vector gradient(const parameters& p, shape cell, real volume, bool opposite) const
    {
        const auto target = volume / p.preferred_height_um;
        const auto area_slope = p.area_tension_pN_per_um + p.area_modulus_pN_per_um3 * (cell.area - target);
        const auto tension = p.perimeter_modulus_pN_per_um * (cell.perimeter - p.preferred_shape_index * sqrt(target));
        const auto half = area_slope * (hi.s - lo.s) / 2;
        const auto low = half + tension * lo.turning_factor(distance, p.radius_um, opposite);
        const auto high = half + tension * hi.turning_factor(distance, p.radius_um, opposite);
        const auto skew = (low * lo.s + high * hi.s) / distance;
        return n * ((low + high) / 2) + t * (opposite ? skew : -skew);
    }
};

// Each neighbor traversal is centered on i. A center farther than 2R away
// cannot cut any point in this cell. No fixed upper bound on polygon degree.
template<bool canonical = false, class Neighborhood, class Index, class Visit>
PC_HOST_DEVICE bool visit_edges(const Neighborhood& cells, Index i, real radius, Visit visit)
{
    return cells.each(i, [&](Index j, vector delta) {
        if (dot(delta, delta) == 0) return false;
        // For a symmetric drag operator, compute both directions in the same
        // local frame, even for a face that is about to disappear.
        const auto flip = canonical && i > j;
        edge face(flip ? delta * real(-1) : delta, radius);
        const auto other_center = flip ? i : j;
        if (cells.each(flip ? j : i, [&](Index k, vector other) {
                return other_center == k || face.clip(other);
            }) && face.hi.s > face.lo.s)
            visit(j, face);
        return true;
    });
}

template<class Neighborhood, class Index>
PC_HOST_DEVICE shape measure(const Neighborhood& cells, Index i, real radius)
{
    constexpr real pi = real(3.14159265358979323846);
    shape cell{0, 0, 2 * pi * radius};
    if (!visit_edges(cells, i, radius, [&](Index, const edge& face) { face.measure(cell, radius); }))
        return {};
    cell.free_length = fmax(real(0), cell.free_length);
    cell.area += cell.free_length * radius / 2;
    cell.perimeter += cell.free_length;
    return cell;
}

PC_HOST_DEVICE inline vector edge_propulsion(const shape& cell, real load_pN, const parameters& p)
{
    if (p.edge_propulsion_fraction == 0 || cell.free_length <= 0 || load_pN <= 0) return {};
    const auto n = cell.exposed_normal_um;
    const auto length = sqrt(dot(n, n));
    if (length == 0) return {};
    const auto available = p.edge_propulsion_fraction * load_pN * fmin(length, cell.free_length) / cell.perimeter;
    return n * (available / length);
}

template<class Neighborhood, class Index, class Shapes>
PC_HOST_DEVICE vector elastic_force(const Neighborhood& cells, Index i, const Shapes& shapes, const parameters& p)
{
    vector total{};
    visit_edges(cells, i, p.radius_um, [&](Index j, const edge& face) {
        const auto own = face.gradient(p, shapes[i], cells.volume(i), false);
        const auto opposite = face.gradient(p, shapes[j], cells.volume(j), true);
        total = total + (own + opposite);
    });
    return total;
}
} // namespace BioFVM::voronoi
