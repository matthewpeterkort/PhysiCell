#pragma once

#include "chemistry_parameters.h"
#include "gpu/host_device.h"

namespace BioFVM
{
struct replication_state
{
    real incorporated{}, analog_incorporated{}, progress{}, stress{}, death_hazard{};
    bool arrested{};

    static PC_HOST_DEVICE replication_state seed(const replication_parameters& parameters, unsigned int phase)
    {
        replication_state state{};
        if (phase == parameters.phase)
            state.progress = parameters.initial_progress * parameters.target;
        state.stress = parameters.initial_stress;
        state.arrested = parameters.arrest > 0 && state.stress >= parameters.arrest;
        return state;
    }

    PC_HOST_DEVICE void start_round()
    {
        progress = 0;
    }

    PC_HOST_DEVICE real consume_hazard()
    {
        const auto result = death_hazard;
        death_hazard = 0;
        return result;
    }

    PC_HOST_DEVICE bool blocks_exit(const replication_parameters& parameters) const
    {
        return progress < parameters.target || arrested;
    }

    PC_HOST_DEVICE void split()
    {
        incorporated *= real(0.5);
        analog_incorporated *= real(0.5);
        start_round();
        death_hazard = 0;
    }
};

}
