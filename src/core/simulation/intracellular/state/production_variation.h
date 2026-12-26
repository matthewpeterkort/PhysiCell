#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/initial.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"

namespace BioFVM
{
class resident_production_variation final
    : public column_matrix<production_variation_state, resident_production_variation_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_production_variation_snapshot;
    using seed_input = chemical_birth;
    using division_input = chemical_birth;

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (enabled())
            seed_variation(write_row(slot), columns(), input.tables.reactions, input.tables.profiles[input.type],
                           input.seed, input.birth);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        const auto& [tables, type, seed, birth] = input;
        if (columns())
        {
            const auto& profile = tables.profiles[type];
            for (unsigned int r = 0; r < profile.reaction_count; ++r)
            {
                const auto& reaction = tables.reactions[profile.reaction_first + r];
                const auto column = reaction.variation.column;
                if (column == no_chemical_index)
                    continue;
                const auto old = row(from)[column];
                auto& parent_state = write_row(from)[column];
                auto& daughter_state = write_row(to)[column];
                parent_state.start(reaction.variation, seed, birth, 1, true, old.activity.active, true, old.capacity.z);
                daughter_state.start(reaction.variation, seed, birth, 0, true, old.activity.active, true, old.capacity.z);
            }
        }
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x50565231, "production variation format");
        archive.template expect<std::uint32_t>(columns(), "production variation columns");
    }
};
}
