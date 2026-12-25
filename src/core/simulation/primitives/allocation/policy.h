#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM::primitives
{
enum class AllocationPolicy : unsigned char { proportional, redistribute, mixed };
}
