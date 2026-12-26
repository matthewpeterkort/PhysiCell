#pragma once

#include "simulation/intracellular/initial.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"

namespace BioFVM
{
class resident_production_variation
{
    friend struct production_variation_binding;
    production_variation_state* rows{};
    unsigned int width{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_production_variation_snapshot;
    using seed_input = chemical_birth;
    using division_input = chemical_birth;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE unsigned columns() const { return width; }
    PC_HOST_DEVICE production_variation_state* row(cell_slot slot) const
    {
        return width ? rows + static_cast<std::size_t>(slot) * width : nullptr;
    }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (rows)
            seed_variation(row(slot), width, input.tables.reactions, input.tables.profiles[input.type],
                           input.seed, input.birth);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        const auto& [tables, type, seed, birth] = input;
        if (width)
        {
            const auto& profile = tables.profiles[type];
            for (unsigned int r = 0; r < profile.reaction_count; ++r)
            {
                const auto& reaction = tables.reactions[profile.reaction_first + r];
                const auto column = reaction.variation.column;
                if (column == no_chemical_index)
                    continue;
                const auto old = row(from)[column];
                auto& parent_state = row(from)[column];
                auto& daughter_state = row(to)[column];
                parent_state.start(reaction.variation, seed, birth, 1, true, old.activity.active, true, old.capacity.z);
                daughter_state.start(reaction.variation, seed, birth, 0, true, old.activity.active, true, old.capacity.z);
            }
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned i = 0; i < width; ++i)
            row(to)[i] = row(from)[i];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, static_cast<std::size_t>(count) * width);
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x50565231, "production variation format");
        archive.template expect<std::uint32_t>(width, "production variation columns");
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        auto& values = snapshot.values;
        values.resize(enabled() ? static_cast<std::size_t>(count) * width : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(production_variation_state));
    }
};
}
