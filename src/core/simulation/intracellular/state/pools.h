#pragma once

#include "simulation/intracellular/state/column.h"
#include "simulation/intracellular/initial.h"
#include "simulation/intracellular/snapshots.h"
#include "simulation/cell/types.h"
#include "simulation/intracellular/state/reaction_tables.h"
#include "simulation/primitives/stochastic/binomial.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/primitives/inheritance/partition.h"

namespace BioFVM
{
class resident_pools final : public column_matrix<real, resident_pools_snapshot>
{
  public:
    static constexpr bool changes_type = false;
    static constexpr bool retains_genome = false;
    static constexpr bool tagged_format = false;
    using snapshot_type = resident_pools_snapshot;
    using seed_input = chemical_birth;
    using division_input = chemical_birth;

    PC_HOST_DEVICE constexpr const real& internal(cell_slot slot, unsigned column) const noexcept
    {
        return row(slot)[column];
    }
    PC_HOST_DEVICE constexpr real& internal(cell_slot slot, unsigned column) noexcept { return row(slot)[column]; }

    PC_HOST_DEVICE void seed(cell_slot slot, const seed_input& input) const
    {
        if (enabled()) seed_pools(write_row(slot), columns(), input.tables.species, input.tables.profiles[input.type]);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const division_input& input) const
    {
        const auto& [tables, type, seed, birth] = input;
        const auto* profiles = tables.profiles;
        const auto* species = tables.species;
        const auto* partition_shares = tables.partition_shares;
        for (unsigned int col = 0; col < columns(); ++col)
        {
            write_row(to)[col] = primitives::split_equally(write_row(from)[col]);
        }
        if (!profiles || !profiles[type].partitions) return;
        const auto& profile = profiles[type];
        for (unsigned int i = 0; i < profile.species_count; ++i)
        {
            const auto& pool = species[profile.species_first + i];
            const auto& rule = pool.partition;
            if (!rule.group) continue;
            auto& retained = write_row(from)[pool.column];
            auto& daughter = write_row(to)[pool.column];
            if (rule.mode == chemical_partition_mode::binomial || rule.mode == chemical_partition_mode::transcript)
            {
                const auto total = retained + daughter;
                const auto molecules = static_cast<std::uint64_t>(
                    static_cast<double>(total) * molecules_per_fmol + 0.5);
                const real share = rule.mode == chemical_partition_mode::transcript ? rule.fraction : real(0.5);
                const auto retained_molecules = cell_binomial(molecules, share, seed, 0, birth,
                                                             binomial_partition_purpose, rule.draw_key);
                retained = real(static_cast<double>(retained_molecules) / molecules_per_fmol);
                daughter = real(static_cast<double>(molecules - retained_molecules) / molecules_per_fmol);
            }
            else if (rule.mode == chemical_partition_mode::empirical)
            {
                const auto row = static_cast<unsigned int>(
                    cell_random(seed, 0, birth, empirical_partition_row_purpose, rule.draw_key) *
                    real(rule.share_count));
                const auto safe_row = row < rule.share_count ? row : rule.share_count - 1;
                const auto share = partition_shares[rule.share_first + safe_row * rule.pool_count +
                                                    rule.pool_order];
                const bool reverse = cell_random(seed, 0, birth, empirical_partition_orientation_purpose,
                                                 rule.draw_key) < real(0.5);
                rule.split(retained, daughter, share, reverse);
            }
            else
                rule.split(retained, daughter, rule.fraction,
                           cell_random(seed, 0, birth, 44, rule.group) < real(0.5));
        }
    }
};
}
