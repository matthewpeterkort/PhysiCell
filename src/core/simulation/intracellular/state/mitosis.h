#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"

namespace BioFVM
{
class resident_mitosis final : public optional_column<resident_mitosis_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_mitosis_snapshot;
    using seed_input = phase_entry;
    using division_input = mitosis_parameters;

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (enabled()) write(slot) = mitotic_progression::seed(input.profile.mitosis, input.phase);
    }

    PC_HOST_DEVICE real target(cell_slot slot, const mitosis_parameters& p, real reference) const
    {
        return at(slot).target(p, reference);
    }

    PC_HOST_DEVICE void enter(cell_slot slot, const phase_entry& input) const
    {
        const auto& p = input.profile.mitosis;
        if (enabled() && input.phase == p.phase) write(slot).enter(p);
    }

    PC_HOST_DEVICE genome_partition divide(cell_slot from, cell_slot to, const mitosis_parameters& p) const
    {
        if (!enabled()) return {};
        if (p.enabled()) return {true, write(from).split(write(to))};
        write(to) = {};
        return {};
    }

    PC_HOST_DEVICE void retained_nuclei(unsigned* nuclei, cell_slot slot) const
    {
        if (nuclei) nuclei[slot] = at(slot).outcome == mitotic_outcome::slippage ? 1 : 2;
    }

    PC_HOST_DEVICE void update_nuclei(unsigned* nuclei, cell_slot from, cell_slot to,
                                      const chemical_profile* profiles, unsigned type) const
    {
        if (!nuclei) return;
        nuclei[to] = 1;
        if (enabled() && profiles[type].mitosis.enabled())
        {
            nuclei[from] = at(from).units != 0;
            nuclei[to] = at(to).units != 0;
        }
    }
};
}
