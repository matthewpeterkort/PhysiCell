#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"

namespace BioFVM::primitives
{
enum class Compartment : unsigned char { cell, nucleus, cytoplasm };

PC_HOST_DEVICE inline real volume(Compartment measure, real total, real nuclear)
{
    if (measure == Compartment::nucleus) return nuclear;
    if (measure == Compartment::cytoplasm) return total - nuclear;
    return total;
}

struct Concentrations
{
    real cell, nucleus{}, cytoplasm{};

    PC_HOST_DEVICE real scale(Compartment measure) const
    {
        if (measure == Compartment::nucleus) return nucleus;
        if (measure == Compartment::cytoplasm) return cytoplasm;
        return cell;
    }
};
}
