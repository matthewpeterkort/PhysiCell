#pragma once

#include "chemistry_parameters.h"
#include "gpu/host_device.h"

namespace BioFVM
{
enum class entry_decision : unsigned char { wait, clock, commit };

struct molecular_checkpoint
{
    bool quiescent{};

    static PC_HOST_DEVICE molecular_checkpoint seed(const checkpoint_parameters& p, real amount, real volume)
    {
        molecular_checkpoint state{};
        state.observe(p, amount, volume);
        return state;
    }

    PC_HOST_DEVICE entry_decision observe(const checkpoint_parameters& p, real amount, real volume)
    {
        const real activity = volume > 0 ? amount * (real(1e3) / volume) : real(0);
        quiescent = quiescent ? activity < p.resume : activity <= p.pause;
        if (quiescent || activity < p.commit)
            return entry_decision::wait;
        return p.molecular ? entry_decision::commit : entry_decision::clock;
    }
};
}
