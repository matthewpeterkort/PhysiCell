#pragma once

#include "simulation/cell/replication/repair/parameters.h"
#include "simulation/primitives/inheritance/partition.h"
#include "gpu/host_device.h"

#include <cmath>

namespace BioFVM
{
struct dna_damage_state
{
    real lesions{};

    PC_HOST_DEVICE void advance(const dna_damage_parameters& p, replication_increment dna,
                                real induction_fraction, real repair_fraction, real dt)
    {
        const real added = p.induction * induction_fraction * dt + p.synthesis_yield * dna.synthesized +
                           p.analog_yield * dna.analog + p.shortage_yield * dna.shortage +
                           p.collapse_yield * dna.collapsed;
        const real exposure = p.repair * repair_fraction * dt;
        // Integrate constant lesion production and first-order repair over this substep.
        const real removed = -expm1(-exposure);
        lesions = lesions * exp(-exposure) + added * (exposure > 0 ? removed / exposure : real(1));
    }

    PC_HOST_DEVICE dna_damage_state split(real daughter_fraction)
    {
        return {primitives::take_fraction(lesions, daughter_fraction)};
    }
};
}
