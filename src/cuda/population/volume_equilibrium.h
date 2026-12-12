#pragma once

#include "../population.h"

#include <cmath>
#include <cstddef>

namespace BioFVM
{
// A type can supply a shared volume only if the live seed is already at a
// fixed point of every update. Reject even one-bit drift in the reconstructed
// compartments. CUDA may contract products with neighbouring additions.
inline bool steady_volume(const gpu_phenotype_input& p)
{
    const auto positive = [](double x) { return std::isnormal(x) && x > 0.0; };
    if (!positive(p.total) || !positive(p.fluid) || !positive(p.nuclear) ||
        !positive(p.nuclear_solid) || !positive(p.cytoplasmic_solid))
        return false;
    // Any finite step times a rate of magnitude at most one stays finite.
    for (const auto rate : {p.fluid_rate, p.nuclear_rate, p.cytoplasmic_rate})
        if (!(std::abs(rate) <= 1.0))
            return false;
    if (std::fma(p.target_fluid, p.total, -p.fluid) != 0.0 ||
        p.target_nuclear != p.nuclear_solid ||
        std::fma(p.target_ratio, p.target_nuclear, -p.cytoplasmic_solid) != 0.0)
        return false;
    const double fraction = p.nuclear / (p.total + 1e-16);
    const double nuclear_fluid = std::fma(fraction, p.fluid, 0.0);
    const double cytoplasmic_fluid = p.fluid - nuclear_fluid;
    return p.nuclear_solid + nuclear_fluid == p.nuclear &&
           std::fma(fraction, p.fluid, p.nuclear_solid) == p.nuclear &&
           std::fma(-fraction, p.fluid, p.fluid) == cytoplasmic_fluid &&
           (p.cytoplasmic_solid + cytoplasmic_fluid) + p.nuclear == p.total;
}

inline bool share_seed_volumes(const resident_population& initial, bool can_die)
{
    if (!initial.cells.empty() || initial.seed_types.size() != initial.types.size() ||
        initial.interactions_enabled || initial.transformations_enabled || initial.asymmetric_enabled ||
        initial.attacks_enabled || can_die)
        return false;

    for (std::size_t type = 0; type < initial.types.size(); ++type)
    {
        const auto& seed = initial.seed_types[type];
        if (seed.type != type || seed.phase != initial.types[type].live_phase || seed.death >= 0 ||
            seed.divide || seed.remove || !steady_volume(seed.phenotype))
            return false;
        const auto& phase = initial.phases[seed.phase].cycle;
        for (auto index = phase.first_link; index < phase.end_link; ++index)
        {
            const auto& link = initial.links[index];
            if (link.rate != 0.0 || std::signbit(link.rate) || link.waits_for_rupture)
                return false;
        }
    }
    return true;
}
} // namespace BioFVM
