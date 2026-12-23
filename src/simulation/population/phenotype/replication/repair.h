#pragma once

#include "simulation/population/storage/chemistry/resident.h"
#include "simulation/cell/chemistry/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/population/phenotype/chemistry/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION bool advance_repair(const resident_chemistry& chemistry, const chemical_profile& profile,
                                            cell_slot slot, const reaction_inputs& inputs, replication_increment dna, real dt)
{
    if (inputs.classes && !chemistry.ledger(slot, profile).advance(
            dna, inputs, chemistry.regulators, chemistry.width ? &chemistry.internal(slot, 0) : nullptr, dt))
        return false;
    if (chemistry.damage)
    {
        auto& damage = chemistry.damage[slot];
        const auto& p = profile.damage;
        damage.advance(p, dna, inputs.modulation(chemistry.regulators, p.induction_regulators),
                       inputs.modulation(chemistry.regulators, p.repair_regulators), dt);
        if (!Kokkos::isfinite(damage.lesions))
            return false;
    }
    return true;
}
}
