#pragma once

#include <cstdint>
#include <string_view>

namespace PhysiCell::chemistry_setup
{
inline unsigned int stable_partition_key(std::string_view name)
{
    std::uint32_t hash = 2166136261u;
    for (const unsigned char byte : name)
        hash = (hash ^ byte) * 16777619u;
    return hash;
}
}
