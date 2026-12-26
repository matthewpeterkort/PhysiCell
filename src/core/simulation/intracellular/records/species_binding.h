#pragma once

#include "simulation/intracellular/records/index.h"
#include "simulation/primitives/inheritance/partition.h"
#include "simulation/primitives/identity/indices.h"

namespace BioFVM
{
enum class chemical_partition_mode : unsigned char { fixed_fraction, empirical, binomial, transcript };
inline constexpr unsigned int empirical_partition_row_purpose = 45;
inline constexpr unsigned int empirical_partition_orientation_purpose = 46;
inline constexpr unsigned int binomial_partition_purpose = 47;

struct chemical_partition
{
    unsigned int group{};
    real fraction{};
    chemical_partition_mode mode{chemical_partition_mode::fixed_fraction};
    unsigned int draw_key{}, share_first{}, pool_order{}, pool_count{}, share_count{};

    PC_HOST_DEVICE void split(real& retained, real& daughter, real share, bool reverse) const
    {
        primitives::repartition(retained, daughter, share, reverse);
    }
};

struct chemical_species
{
    unsigned int column;
    bool membrane;
    real initial;
    chemical_partition partition{};
    bool counted{};

    static chemical_species alias(primitives::FieldId id) { return {id.value, true, 0}; }
    static chemical_species internal(primitives::PoolColumn id, real amount) { return {id.value, false, amount}; }
};
}
