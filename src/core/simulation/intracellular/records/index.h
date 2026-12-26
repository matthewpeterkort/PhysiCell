#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include "simulation/primitives/quantities/molecules.h"
#include <limits>
#include <cstdint>

namespace BioFVM
{
inline constexpr unsigned int no_chemical_index = std::numeric_limits<unsigned int>::max();
using primitives::maximum_counted_molecules;
using primitives::molecules_per_fmol;
}
