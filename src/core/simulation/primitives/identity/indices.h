#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM::primitives
{
struct SpeciesId { unsigned int value; };
struct FieldId { unsigned int value; };
struct PoolColumn { unsigned int value; };

struct IndexRange
{
    unsigned int first{}, end{};
};
}
