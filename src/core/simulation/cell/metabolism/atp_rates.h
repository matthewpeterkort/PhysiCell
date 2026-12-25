#pragma once

#include "simulation/cell/metabolism/parameters.h"

namespace BioFVM
{
struct atp_flux_values
{
    real oxidative, glycolytic, total, linked, leak, unassigned;
};

// Production rates in fmol/cell/min. The partition fractions are explicit
// inputs; this function does not represent an ATP pool.
PC_HOST_DEVICE inline atp_flux_values atp_production_rates(const resident_atp& accounting,
                                                            real oxygen, real lactate)
{
    const auto o2 = oxygen > real(0) ? oxygen : real(0);
    const auto lac = lactate > real(0) ? lactate : real(0);
    const auto linked = accounting.atp_linked_fraction * o2;
    const auto leak = accounting.leak_fraction * o2;
    const auto oxidative = accounting.p_to_o2 * (linked + accounting.leak_weight * leak);
    const auto glycolytic = accounting.glycolytic_yield * lac;
    return {oxidative, glycolytic, oxidative + glycolytic, linked, leak, o2 - linked - leak};
}
}
