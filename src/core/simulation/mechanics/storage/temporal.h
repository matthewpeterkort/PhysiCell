#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/mechanics/state/temporal.h"

namespace BioFVM
{
using temporal_adaptation_binding = column_binding<resident_temporal_adaptation>;
using temporal_twiddle_binding = column_binding<resident_temporal_twiddle>;
using temporal_memory_binding = column_binding<resident_temporal_memory>;
using temporal_persistence_binding = column_binding<resident_temporal_persistence>;
}
