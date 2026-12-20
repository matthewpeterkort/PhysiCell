#pragma once

#include <cstdint>

namespace BioFVM
{
struct hybrid_metabolism_diagnostics
{
    unsigned long long eligible{};
    unsigned long long leaders{};
    unsigned long long comparisons{};
    unsigned long long voxel_solves{};
};

struct buffer_shared_diagnostics
{
    unsigned long long voxel_solves{};
    unsigned long long cells{};
    unsigned long long cleared{};
};
}
