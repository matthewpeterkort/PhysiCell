#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/mechanics/state/temporal.h"

namespace BioFVM
{
using temporal_adaptation_binding = column_binding<resident_temporal_adaptation>;
}
