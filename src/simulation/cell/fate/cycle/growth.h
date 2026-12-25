#pragma once

#include "simulation/precision.h"
#include "gpu/host_device.h"

namespace BioFVM
{
enum class supply_source : unsigned char { none, concentration, uptake };

struct response_curve
{
    real half{}, power{1};

    PC_HOST_DEVICE inline real activation(real value) const;
};

struct growth_control
{
    response_curve nutrient, crowding, biomass;
    supply_source source{};
    unsigned int input{};
    real entry_rate{};
};

struct hypoxia_response
{
    real threshold{}, induction_time{}, recovery_time{}, initial{};
    unsigned int substrate{};

    PC_HOST_DEVICE inline real advance(real memory, real oxygen, real dt) const;
};
}
