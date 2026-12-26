#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"

namespace BioFVM
{
class resident_mitosis
{
    friend struct mitosis_binding;
    mitotic_progression* rows{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    using snapshot_type = resident_mitosis_snapshot;
    using seed_input = phase_entry;
    using division_input = mitosis_parameters;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE mitotic_progression& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (rows) rows[slot] = mitotic_progression::seed(input.profile.mitosis, input.phase);
    }

    PC_HOST_DEVICE real target(cell_slot slot, const mitosis_parameters& p, real reference) const
    {
        return rows[slot].target(p, reference);
    }

    PC_HOST_DEVICE void enter(cell_slot slot, const phase_entry& input) const
    {
        const auto& p = input.profile.mitosis;
        if (rows && input.phase == p.phase) rows[slot].enter(p);
    }

    PC_HOST_DEVICE genome_partition divide(cell_slot from, cell_slot to, const mitosis_parameters& p) const
    {
        if (!rows) return {};
        if (p.enabled()) return {true, rows[from].split(rows[to])};
        rows[to] = {};
        return {};
    }

    PC_HOST_DEVICE void retained_nuclei(unsigned* nuclei, cell_slot slot) const
    {
        if (nuclei) nuclei[slot] = rows[slot].outcome == mitotic_outcome::slippage ? 1 : 2;
    }

    PC_HOST_DEVICE void update_nuclei(unsigned* nuclei, cell_slot from, cell_slot to,
                                      const chemical_profile* profiles, unsigned type) const
    {
        if (!nuclei) return;
        nuclei[to] = 1;
        if (rows && profiles[type].mitosis.enabled())
        {
            nuclei[from] = rows[from].units != 0;
            nuclei[to] = rows[to].units != 0;
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (rows) rows[to] = rows[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, count);
    }

    template<class Archive> void check_format(Archive& archive) const
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x4d495401, "mitotic progression format");
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        snapshot.enabled = enabled();
        auto& values = snapshot.values;
        values.resize(enabled() ? count : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(mitotic_progression));
    }
};
}
