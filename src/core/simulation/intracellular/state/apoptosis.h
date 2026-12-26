#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"
#include "simulation/primitives/stochastic/random_bits.h"

namespace BioFVM
{
class resident_apoptosis final : public optional_column<resident_apoptosis_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_apoptosis_snapshot;
    using seed_input = chemical_birth;
    using division_input = chemical_birth;

    PC_HOST_DEVICE void renew(cell_slot slot, const seed_input& input, unsigned sister) const
    {
        if (!enabled()) return;
        const auto bits = cell_random_bits(input.seed, 0, input.birth, 42, sister);
        write(slot) = {};
        write(slot).arm(input.tables.profiles[input.type].apoptosis, (double(bits >> 32) + 0.5) * 0x1.0p-32);
    }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const { renew(slot, input, 0); }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        renew(from, input, 1);
        renew(to, input, 0);
    }
};
}
