#pragma once

#include "simulation/precision.h"
#include "simulation/field/records/mesh/wet_column.h"

namespace BioFVM
{
struct gpu_gradient_spacing
{
    real dx, dy, dz;
    well_section section{};
};
}
