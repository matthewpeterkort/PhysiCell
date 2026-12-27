#pragma once
#include "gpu/voxel_sort_workspace.h"
#include <algorithm>
#include <utility>
#include <vector>

namespace BioFVM::gpu
{
template<class Key, class Value>
void stable_sort_by_key(const ExecutionSpace&, Key* keys, Value* values, std::size_t count)
{
    std::vector<std::pair<Key, Value>> pairs(count);
    for (std::size_t i = 0; i < count; ++i)
        pairs[i] = {keys[i], values[i]};
    std::stable_sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });
    for (std::size_t i = 0; i < count; ++i)
    {
        keys[i] = pairs[i].first;
        values[i] = pairs[i].second;
    }
}

template<class Key, class Row>
void voxel_sort_workspace::reserve(Key*, Key*, Row*, Row*, std::size_t, int) {}

template<class Key, class Row>
void voxel_sort_workspace::sort(const ExecutionSpace& space, Key*& keys, Key*, Row*& rows, Row*&,
                                std::size_t count, int)
{
    stable_sort_by_key(space, keys, rows, count);
}
}
