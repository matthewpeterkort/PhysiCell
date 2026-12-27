#pragma once

#include "simulation/cell/types.h"
#include "simulation/mechanics/plate/parameters.h"
#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM
{
// Circular projection for pair mechanics. Volume, nuclear and exchange geometry
// remain the responsibility of their original owners.
struct cell_footprint
{
    real area{}, traction{};
    static constexpr real pi = real(3.14159265358979323846);

    PC_HOST_DEVICE real radius() const { return sqrt(area / pi); }

    PC_HOST_DEVICE static real limit(real requested, real volume, const spreading_parameters& p)
    {
        return fmax(volume / p.maximum_height, fmin(volume / p.minimum_height, requested));
    }

    PC_HOST_DEVICE void adjust(const spreading_parameters& p, real volume, real radius, bool attached)
    {
        if (!attached || !p.traction_min) traction = 0;
        if (!p.target_area || (!attached && p.round_on_release))
            area = pi * radius * radius;
        else
            area = limit(area, volume, p);
    }

    PC_HOST_DEVICE static cell_footprint seed(const spreading_parameters& p, real volume, real radius,
                                             bool attached, real measured_area = 0)
    {
        cell_footprint result{measured_area > 0 ? measured_area : p.initial_area, p.initial_force};
        result.adjust(p, volume, radius, attached);
        return result;
    }

    PC_HOST_DEVICE division_offsets divide(cell_footprint& other, const spreading_parameters& p, real volume,
                                           real radius, bool attached)
    {
        const bool rounding = p.division == footprint_division::round;
        area = rounding ? pi * radius * radius : area * real(0.5);
        traction = rounding ? 0 : traction * real(0.5);
        adjust(p, volume, radius, attached);
        other = *this;
        if (!attached || p.division != footprint_division::bisect) return {};
        // A semicircle's centroid is 4R/(3π) from the diameter. The division
        // vector already has the length of the undivided footprint radius.
        constexpr real offset = 4 / (3 * pi);
        return {-offset, offset};
    }

    // Integrate dA/dt = (target-A)/tau and dF/dt = (stress*A-F)/tau_F
    // on one interval with a fixed volume and attachment state.
    PC_HOST_DEVICE void advance(const spreading_parameters& p, real dt, real volume, real radius, bool attached)
    {
        adjust(p, volume, radius, attached);
        if (!p.target_area || (!attached && p.round_on_release)) return;
        const auto target = limit(attached ? p.target_area : pi * radius * radius, volume, p);
        const auto da = area - target;
        const real decay = exp(-dt / p.relaxation_min);
        area = target + da * decay;
        if (!p.traction_min || !attached) return;
        const auto x = dt / p.traction_min;
        const real df = exp(-x);
        const auto difference = x - dt / p.relaxation_min;
        // Stable integral of the moving area, including coincident time constants.
        const real weight = difference == 0 ? x * df :
            x * fmax(decay, df) * (-expm1(-fabs(difference)) / fabs(difference));
        traction = fmax(real(0), traction * df + p.traction_pN_per_um2 * (target * -expm1(-x) + da * weight));
    }
};
}
