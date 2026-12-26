#pragma once

#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"
#include "simulation/primitives/stochastic/random_bits.h"

namespace BioFVM
{
class resident_apoptosis
{
    friend struct apoptosis_binding;
    intrinsic_apoptosis* rows{};

  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_apoptosis_snapshot;
    using seed_input = chemical_birth;
    using division_input = chemical_birth;

    PC_HOST_DEVICE bool enabled() const { return rows != nullptr; }
    PC_HOST_DEVICE intrinsic_apoptosis& at(cell_slot slot) const { return rows[slot]; }

    PC_HOST_DEVICE void renew(cell_slot slot, const seed_input& input, unsigned sister) const
    {
        if (!rows) return;
        const auto bits = cell_random_bits(input.seed, 0, input.birth, 42, sister);
        rows[slot] = {};
        rows[slot].arm(input.tables.profiles[input.type].apoptosis, (double(bits >> 32) + 0.5) * 0x1.0p-32);
    }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const { renew(slot, input, 0); }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        renew(from, input, 1);
        renew(to, input, 0);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        if (rows) rows[to] = rows[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (rows) stream.column(rows, count);
    }

    template<class Download> void capture(snapshot_type& snapshot, cell_slot count, Download download) const
    {
        snapshot.enabled = enabled();
        auto& values = snapshot.values;
        values.resize(enabled() ? count : 0);
        if (!values.empty()) download(values.data(), rows, values.size() * sizeof(intrinsic_apoptosis));
    }
};
}
