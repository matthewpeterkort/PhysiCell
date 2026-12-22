#pragma once

#include "well_fluid.h"

namespace BioFVM
{
// Fractions of one operation. For each wet voxel, sample before mixing fresh
// liquid. The local mixture fills its own capacity first. Surpluses supply
// deficits proportionally, without assuming that the whole well is stirred.
struct delivery_voxel
{
    double fraction{}, removed_ml{}, retain{}, add{}, surplus_ml{}, deficit{};
};

struct liquid_delivery
{
    std::vector<delivery_voxel> voxels;
    double displaced_ml{};

    liquid_delivery(const fluid_program& program, std::size_t count, const liquid_event& event,
                    const fluid_transfer& transfer);
};
}
