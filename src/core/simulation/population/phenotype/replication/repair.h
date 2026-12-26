#pragma once

#include "simulation/intracellular/state/resident.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/intracellular/population/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION bool advance_repair(const resident_chemistry& chemistry, const chemical_profile& profile,
                                            cell_slot slot, const reaction_inputs& inputs, replication_increment dna, real dt)
{
    const auto& tables = chemistry.persistent.reaction_tables;
    if (inputs.classes && !chemistry.persistent.lesions.ledger(slot, profile).advance(
            dna, inputs, tables.regulators, chemistry.persistent.pools.row(slot), dt))
        return false;
    if (chemistry.persistent.dna_damage.enabled())
    {
        auto& damage = chemistry.persistent.dna_damage.at(slot);
        const auto& p = profile.damage;
        damage.advance(p, dna, inputs.modulation(tables.regulators, p.induction_regulators),
                       inputs.modulation(tables.regulators, p.repair_regulators), dt);
        if (!Kokkos::isfinite(damage.lesions))
            return false;
    }
    return true;
}
}
