#pragma once

#include "gpu/host_device.h"
#include "simulation/coordinates.h"
#include "simulation/mechanics/voronoi/parameters.h"

#include <cmath>
#include <limits>
#include <type_traits>

namespace BioFVM::voronoi
{
PC_HOST_DEVICE inline real dot(vector a, vector b) { return a.x * b.x + a.y * b.y; }
PC_HOST_DEVICE inline vector operator*(vector a, real b) { return {a.x * b, a.y * b}; }
PC_HOST_DEVICE inline vector operator+(vector a, vector b) { return {a.x + b.x, a.y + b.y}; }

PC_HOST_DEVICE inline real free_edge_fraction(const shape& cell)
{
    return cell.free_length / cell.perimeter;
}

PC_HOST_DEVICE inline double neighborhood_weight(vector delta, real radius)
{
    const auto reach = 2. * radius;
    const auto distance = fmax(0., 1. - dot(delta, delta) / (reach * reach));
    return distance * distance;
}

struct boundary_normal
{
    double x{}, y{};

    PC_HOST_DEVICE void add(const shape& cell, double weight = 1.)
    {
        if (cell.free_length <= 0) return;
        const auto n = cell.exposed_normal_um;
        const double length = hypot(double(n.x), double(n.y));
        if (length == 0) return;
        const auto exposure = fmin(length, double(cell.free_length)) / cell.perimeter;
        x += weight * (n.x / length * exposure);
        y += weight * (n.y / length * exposure);
    }
};

PC_HOST_DEVICE inline real area_response(real area, real half, real hill)
{
    const real ratio = pow(fmin(area, half) / fmax(area, half), hill);
    return (area < half ? ratio : real(1)) / (1 + ratio);
}

// Coordinates on a bisector: x = n*d/2 + t*s in the cell's own frame.
// If another center bounds the edge, store it in this same (n,t) basis.
struct corner
{
    real normal{}, tangent{};

    PC_HOST_DEVICE real turning_factor(real s, real distance, real radius) const
    {
        if (tangent == 0)
            return fabs(s) / (radius + distance / 2);
        const auto a = normal;
        const auto b = fabs(tangent);
        const auto magnitude = sqrt(a * a + b * b);
        return a >= 0 ? b / (magnitude + a) : (magnitude - a) / b;
    }
};

struct endpoint
{
    real s;
    corner first{}, second{};

    PC_HOST_DEVICE bool on_free_arc() const { return first.tangent == 0 && second.tangent == 0; }

    PC_HOST_DEVICE static endpoint cut(real s, real normal, real tangent, real distance)
    {
        return {s, {normal, tangent}, {distance - normal, tangent}};
    }

    PC_HOST_DEVICE real turning_factor(real distance, real radius, bool opposite) const
    {
        return (opposite ? second : first).turning_factor(s, distance, radius);
    }

    // At a four-way vertex the next positive-length side can belong to a
    // different neighbor on each side of the bisector. Skip the diagonal.
    PC_HOST_DEVICE void merge(endpoint other, real distance, real radius)
    {
        if (other.first.turning_factor(s, distance, radius) > first.turning_factor(s, distance, radius))
            first = other.first;
        if (other.second.turning_factor(s, distance, radius) > second.turning_factor(s, distance, radius))
            second = other.second;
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

    PC_HOST_DEVICE bool clip(vector other, real tolerance, bool& ambiguous)
    {
        const auto a = dot(n, other);
        const auto b = dot(t, other);
        const auto rhs = (dot(other, other) - distance * a) / 2;
        if (fabs(b * hi.s - rhs) <= tolerance || fabs(b * lo.s - rhs) <= tolerance)
        {
            ambiguous = true;
            return false;
        }
        if (b > 0 && b * hi.s > rhs)
            hi = endpoint::cut(rhs / b, a, b, distance);
        else if (b < 0 && b * lo.s > rhs)
            lo = endpoint::cut(rhs / b, a, b, distance);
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

    // At each exposed end the two arcs lose 2R acos(d/2R) of free length.
    // Its derivative R/|s| diverges at first contact. Cap each end separately.
    PC_HOST_DEVICE vector free_edge_force(const parameters& p) const
    {
        const int exposed = int(lo.on_free_arc()) + int(hi.on_free_arc());
        if (!exposed) return {};
        const auto half_chord = fabs(lo.on_free_arc() ? lo.s : hi.s);
        const auto& law = p.free_edge_tension;
        const auto pull = fmin(law.junction_force_limit_pN, law.tension_pN * (p.radius_um / half_chord));
        return n * (exposed * pull);
    }

    // A moving bisector changes area by the integral of normal displacement.
    // The perimeter derivative at each end is that displacement times tan(turn/2).
    PC_HOST_DEVICE vector gradient(const parameters& p, shape cell, real volume, active_tension active, bool opposite) const
    {
        const auto target = volume / p.preferred_height_um;
        auto area_slope = p.area_tension_pN_per_um + p.area_modulus_pN_per_um3 * (cell.area - target);
        area_slope += active.area_pN_per_um;
        const auto& crowding = p.crowding_tension;
        if (crowding.maximum_pN_per_um > 0)
            area_slope += crowding.maximum_pN_per_um * area_response(crowding.half_area_um2, cell.area, crowding.area_hill);
        const auto tension = p.perimeter_modulus_pN_per_um * (cell.perimeter - p.preferred_shape_index * sqrt(target))
                             + active.line_pN;
        const auto half = area_slope * (hi.s - lo.s) / 2;
        const auto low = half + tension * lo.turning_factor(distance, p.radius_um, opposite);
        const auto high = half + tension * hi.turning_factor(distance, p.radius_um, opposite);
        const auto skew = (low * lo.s + high * hi.s) / distance;
        return n * ((low + high) / 2) + t * (opposite ? skew : -skew);
    }
};

PC_HOST_DEVICE inline double clipping_coordinate(fixed_coordinate p) { return p.ticks(); }
PC_HOST_DEVICE inline double clipping_coordinate(double p) { return p; }

// When two cuts nearly coincide, order them before rounding the edge length.
// With displacement d to the second center, a point on the bisector is
// d/2 + u * rot90(d). A third center k requires 2u cross(d,k) <= k.(k-d).
template<class Neighborhood, class Index>
PC_HOST_DEVICE bool refine_edge(const Neighborhood& cells, Index i, Index j, real radius, edge& face)
{
    const auto offset = [&](Index k, unsigned axis) {
        return clipping_coordinate(cells.position(k)[axis]) - clipping_coordinate(cells.position(i)[axis]);
    };
    const double dx = offset(j, 0), dy = offset(j, 1);
    constexpr double units = std::is_same_v<coordinate, fixed_coordinate> ? fixed_coordinate::scale : 1;
    const double r = radius * units;
    const double square = dx * dx + dy * dy;
    const double projection_scale = 1 / (sqrt(square) * units);
    const auto extent = sqrt(fmax(0., r * r / square - 0.25));
    double low = -extent, high = extent;
    face.lo = {real(low * face.distance)};
    face.hi = {real(high * face.distance)};
    return high > low && cells.each(i, [&](Index k, vector) {
        if (k == j) return true;
        const double x = offset(k, 0), y = offset(k, 1);
        const double cross = dx * y - dy * x;
        const double rhs = x * (x - dx) + y * (y - dy);
        if (cross == 0) return rhs >= 0;
        auto& bound = cross > 0 ? high : low;
        auto& tip = cross > 0 ? face.hi : face.lo;
        const double u = rhs / (2 * cross);
        if (cross > 0 ? u > bound : u < bound) return true;
        const auto a = real((dx * x + dy * y) * projection_scale);
        const auto cut = endpoint::cut(real(u * face.distance), a, real(cross * projection_scale), face.distance);
        if (u == bound)
            tip.merge(cut, face.distance, radius);
        else
        {
            bound = u;
            tip = cut;
        }
        return high > low;
    });
}

enum class face_frame { local, shared };

// Each neighbor traversal is centered on i. A center farther than 2R away
// cannot cut any point in this cell. No fixed upper bound on polygon degree.
template<face_frame frame = face_frame::local, class Neighborhood, class Index, class Visit>
PC_HOST_DEVICE bool visit_edges(const Neighborhood& cells, Index i, real radius, Visit visit)
{
    return cells.each(i, [&](Index j, vector delta) {
        if (dot(delta, delta) == 0) return false;
        const auto flip = frame == face_frame::shared && i > j;
        edge face(flip ? delta * real(-1) : delta, radius);
        const auto first = flip ? j : i, second = flip ? i : j;
        // The residual compares products of lengths up to two radii. The
        // tolerance only selects the calculation, never a minimum edge size.
        const real tolerance = 32 * std::numeric_limits<real>::epsilon() * radius * radius;
        bool ambiguous = false;
        const auto kept = cells.each(first, [&](Index k, vector other) {
            return second == k || face.clip(other, tolerance, ambiguous);
        });
        if (ambiguous ? refine_edge(cells, first, second, radius, face) : kept && face.hi.s > face.lo.s)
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

template<class Neighborhood, class Index, class Shapes, class Tension>
PC_HOST_DEVICE vector elastic_force(const Neighborhood& cells, Index i, const Shapes& shapes, const parameters& p,
                                    Tension tension)
{
    vector total{};
    const auto active = tension(i);
    visit_edges<face_frame::shared>(cells, i, p.radius_um, [&](Index j, const edge& face) {
        const auto reverse = i > j;
        const auto own = face.gradient(p, shapes[i], cells.volume(i), active, reverse);
        const auto other = face.gradient(p, shapes[j], cells.volume(j), tension(j), !reverse);
        auto force = own + other;
        if (p.free_edge_tension.tension_pN > 0)
            force = force + face.free_edge_force(p);
        total = total + (reverse ? force * real(-1) : force);
    });
    return total;
}
} // namespace BioFVM::voronoi
