#pragma once

#include "simulation/coordinates.h"
#include "simulation/mechanics/plate/fiber_turnover.h"
#include "simulation/mechanics/plate/footprint.h"
#include "simulation/mechanics/plate/parameters.h"

namespace BioFVM
{
// Area of the segment above a chord of a unit circle. Use the same chord
// length for both segments so a large pattern and small cell stay accurate.
PC_HOST_DEVICE inline double circular_segment(double height, double half_chord)
{
    return ::atan2(half_chord, height) - height * half_chord;
}

PC_HOST_DEVICE inline real coated_fraction(const coating_disk& disk, const position_frame& frame,
                                          const coordinate* position, real radius)
{
    const double R = disk.radius_um;
    if (R == 0 || disk.exterior_fraction == 1) return 1;
    const auto dx = frame.world(position[0], 0) - disk.center_x_um;
    const auto dy = frame.world(position[1], 1) - disk.center_y_um;
    const double d = ::hypot(dx, dy);
    const double r = radius;
    if (d + r <= R) return 1;
    if (d >= R + r) return disk.exterior_fraction;
    const auto ratio = R / r;
    double inside = ratio * ratio;
    if (d + R > r)
    {
        constexpr double pi = 3.14159265358979323846;
        const auto x = ((d - R) * (d + R) + r * r) / (2 * d);
        const auto h = ::sqrt(::fmax(0., (r - x) * (r + x)));
        const auto small = circular_segment(x / r, h / r);
        const auto large = circular_segment((d - x) / R, h / R);
        inside = ::fmin(1., ::fmax(0., (small + ratio * ratio * large) / pi));
    }
    return real(disk.exterior_fraction + (1. - disk.exterior_fraction) * inside);
}

PC_HOST_DEVICE inline cell_footprint seed_cell_footprint(const spreading_parameters& p, real volume, real radius,
    bool attached, real measured_area, const coating_disk& coating, const position_frame& frame,
    const coordinate* position, real measured_traction = -1)
{
    auto result = cell_footprint::seed(p, volume, radius, attached, measured_area);
    if (p.initial_traction == initial_traction_mode::equilibrium && attached)
    {
        const auto fibers = basal_fiber_state::seed(p.turnover, attached);
        result.traction = p.traction_pN_per_um2 * fibers.fraction(p.turnover) * result.area *
                          coated_fraction(coating, frame, position, result.radius());
    }
    if (measured_traction >= 0) result.traction = measured_traction;
    return result;
}

// A fraction of the contact disk presents the original ligand density.
// Existing bonds keep their off-rate. The contact geometry at the opening
// of each diffusion step sets the on-rate and traction target for that step.
PC_HOST_DEVICE inline plate_parameters local_plate(plate_parameters p, real fraction, real strain)
{
    auto& spread = p.spreading;
    if (strain != spread.contractile_strain)
        spread.traction_pN_per_um2 = spread.traction_modulus_pN_per_um2 * strain;
    p.attachment_per_min *= fraction;
    spread.traction_pN_per_um2 *= fraction;
    return p;
}
}
