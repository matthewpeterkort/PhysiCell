#pragma once

#include "simulation/cell/metabolism/uptake.h"
#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/oxidation.h"
#include "simulation/field/records/mesh/spacing.h"
#include "simulation/field/records/mesh/wet_column.h"

#include <cmath>

namespace BioFVM
{
struct gpu_resident_cells;

void resident_support_exchange(gpu_resident_cells& p, real dt);

struct support_box
{
    double minimum[3]{}, clipped_min[3]{}, clipped_max[3]{}, spacing[3]{};
    int first[3]{}, last[3]{};
    well_section section{};
    double bottom{}, top{}, normalization{1};
    unsigned int width{};


    PC_HOST_DEVICE bool initialize(const double center[3], double half, const real grid_minimum[3],
                                   const real grid_spacing[3], const unsigned int extent[3])
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            minimum[axis] = static_cast<double>(grid_minimum[axis]);
            spacing[axis] = static_cast<double>(grid_spacing[axis]);
            const double upper = minimum[axis] + spacing[axis] * static_cast<double>(extent[axis]);
            const double low = fmax(center[axis] - half, minimum[axis]);
            const double high = fmin(center[axis] + half, upper);
            clipped_min[axis] = low;
            clipped_max[axis] = high;
            if (!(high > low))
                return false;
            const double local_low = low - minimum[axis];
            const double local_high = high - minimum[axis];
            int begin = static_cast<int>(floor(local_low / spacing[axis]));
            int end = static_cast<int>(floor(local_high / spacing[axis]));
            if (begin < 0)
                begin = 0;
            if (begin >= static_cast<int>(extent[axis]))
                begin = static_cast<int>(extent[axis]) - 1;
            if (end < begin)
                end = begin;
            if (end >= static_cast<int>(extent[axis]))
                end = static_cast<int>(extent[axis]) - 1;
            first[axis] = begin;
            last[axis] = end;
        }
        return true;
    }

    PC_HOST_DEVICE double axis_weight(int axis, int index) const
    {
        const double left = minimum[axis] + spacing[axis] * static_cast<double>(index);
        const double right = left + spacing[axis];
        const double overlap = fmax(0.0, fmin(clipped_max[axis], right) - fmax(clipped_min[axis], left));
        const double total = clipped_max[axis] - clipped_min[axis];
        return total > 0.0 ? overlap / total : 0.0;
    }
};

PC_HOST_DEVICE inline double support_box_side(real volume)
{
    return cbrt(static_cast<double>(volume));
}

PC_HOST_DEVICE inline real support_weight(const support_box& box, int ix, int iy, int iz)
{
    const double wx = box.axis_weight(0, ix);
    if (!(wx > 0.0))
        return real(0);
    const double wy = box.axis_weight(1, iy);
    if (!(wy > 0.0))
        return real(0);
    if (box.section.columns)
    {
        const auto voxel = static_cast<unsigned int>(iy) * box.width + ix;
        const auto dz = box.spacing[2] * box.section.height_scale(voxel);
        const auto overlap = fmax(0., fmin(box.top, dz * (iz + 1)) - fmax(box.bottom, dz * iz));
        return real(wx * wy * overlap * box.normalization);
    }
    const double wz = box.axis_weight(2, iz);
    if (!(wz > 0.0))
        return real(0);
    return static_cast<real>(wx * wy * wz);
}

PC_HOST_DEVICE inline unsigned int support_voxel(const support_box& box, const unsigned int extent[3],
                                                  int ix, int iy, int iz)
{
    return static_cast<unsigned int>(ix) +
           extent[0] * (static_cast<unsigned int>(iy) + extent[1] * static_cast<unsigned int>(iz));
}

struct support_scalar_parameters
{
    bool membrane{};
    real amount{}, volume{}, inward{}, outward{}, vmax{}, km{}, dt{};
};

PC_HOST_DEVICE inline membrane_flux_eval support_scalar_evaluate(const support_scalar_parameters& parameters,
                                                                  real external)
{
    if (parameters.membrane)
        return membrane_exchange_step(parameters.amount, parameters.volume, parameters.inward,
                                      parameters.outward, parameters.vmax, parameters.km,
                                      parameters.dt, external);
    auto value = direct_uptake_step(parameters.vmax, parameters.km, external);
    value.x = external;
    return value;
}

PC_HOST_DEVICE inline membrane_flux_eval solve_support_scalar(
    const support_scalar_parameters& parameters, real external, real per_fmol)
{
    if (!(external > real(0)) || (!parameters.membrane && !(parameters.vmax > real(0))))
        return {0, 0, 0, 0};
    const real high_initial = external + (parameters.membrane ? parameters.amount * per_fmol : real(0));
    if (!(high_initial > real(0)))
        return {0, 0, 0, 0};
    real low = 0;
    real high = high_initial;
    real guess = external > 0 ? external : real(0);
    membrane_flux_eval value{};
    for (int iteration = 0; iteration < 32; ++iteration)
    {
        value = support_scalar_evaluate(parameters, guess);
        const auto residual = guess - external + per_fmol * parameters.dt * value.flux;
        const auto derivative = real(1) + per_fmol * parameters.dt * value.slope;
        if (residual > 0)
            high = guess;
        else
            low = guess;
        if (residual == 0)
            break;
        real next = derivative > 0 ? guess - residual / derivative : real(0.5) * (low + high);
        if (!(next > low && next < high))
            next = real(0.5) * (low + high);
        if (fabs(next - guess) <= real(1e-10) * (real(1) + high))
        {
            guess = next;
            break;
        }
        guess = next;
    }
    return support_scalar_evaluate(parameters, guess);
}

PC_HOST_DEVICE inline membrane_flux_eval membrane_internal_from_flux(
    real amount, real volume, real vmax, real km, real dt, real flux)
{
    const real cap = volume * real(1e-3);
    const real R = amount + dt * flux;
    if (!(R > real(0)))
        return {0, flux, 0, 0};
    const real aq = cap;
    const real bq = aq * km + dt * vmax - R;
    const real disc = bq * bq + real(4) * aq * R * km;
    const real root = sqrt(disc);
    const real x = bq < 0 ? (root - bq) / (real(2) * aq) :
        (real(2) * R * km) / (bq + root);
    const real consumed = vmax * x / (km + x);
    return {x, flux, consumed, 0};
}

}
