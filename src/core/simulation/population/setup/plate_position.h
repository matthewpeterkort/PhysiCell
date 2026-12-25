#pragma once

#include "simulation/field/host/well_fluid.h"
#include "simulation/coordinates.h"

#include <stdexcept>

namespace PhysiCell
{
// Check the supplied position before rounding and the actual resident
// position afterwards. Never admit a dry point by rounding it into water.
inline int plate_column(const BioFVM::fluid_program& fluid, double x, double y,
                        const BioFVM::position_frame& frame, const BioFVM::coordinate (&position)[3])
{
    if (fluid.wet_column(x, y) < 0)
        throw std::invalid_argument("Cell position outside wet well geometry");
    const auto column = fluid.wet_column(frame.world(position[0], 0), frame.world(position[1], 1));
    if (column < 0)
        throw std::invalid_argument("Rounded cell position outside wet well geometry. Use PRECISION=fp64.");
    return column;
}
}
