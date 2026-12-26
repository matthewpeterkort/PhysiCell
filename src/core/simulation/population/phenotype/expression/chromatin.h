#pragma once

#include "simulation/intracellular/state/resident.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/intracellular/population/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION void advance_chromatin(const resident_chemistry& chemistry, const chemical_profile& profile,
                                              cell_slot slot, const reaction_inputs& inputs, replication_increment dna, real dt)
{
    const auto& tables = chemistry.persistent.reaction_tables;
    for (auto i = profile.locus_first; i < profile.locus_end; ++i)
    {
        const auto& locus = chemistry.persistent.chromatin.parameters()[i];
        auto& occupancy = chemistry.persistent.chromatin.row(slot)[locus.column];
        real coverage{};
        const auto target = chemistry.round_parameters(slot, profile).target;
        if (target > 0)
        {
            const auto resected = profile.forks.responds() ?
                chemistry.persistent.fork_response.at(slot).resected * profile.forks.fmol_per_bp : real(0);
            const auto first_pass = chemistry.persistent.replication.at(slot).progress + resected;
            coverage = fmin(real(1), first_pass / target);
            const real prior = fmax(real(0), (first_pass - dna.synthesized - dna.analog) / target);
            occupancy.covered = fmax(occupancy.covered, fmin(real(1), prior));
        }
        occupancy.advance(locus, inputs.modulation(tables.regulators, locus.writer),
                          inputs.modulation(tables.regulators, locus.eraser), dt, coverage);
    }
}
}
