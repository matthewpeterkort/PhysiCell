#pragma once

#include "gpu/execution.h"
#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>

#include <algorithm>
#include <utility>
#include <vector>

namespace BioFVM::gpu
{
template<class Key, class Value>
void stable_sort_by_key(const ExecutionSpace& space, Key* keys, Value* values, std::size_t count)
{
    if (count < 2)
        return;
    auto& queue = space.sycl_queue();
    // The CPU regression device can run with its OpenCL vectorizer disabled.
    // oneDPL's device radix sort requires subgroup vectorization.
    if (queue.get_device().is_cpu())
    {
        space.fence("CPU sort inputs");
        std::vector<Key> host_keys(count);
        std::vector<Value> host_values(count);
        queue.memcpy(host_keys.data(), keys, count * sizeof(Key)).wait_and_throw();
        queue.memcpy(host_values.data(), values, count * sizeof(Value)).wait_and_throw();
        std::vector<std::pair<Key, Value>> pairs(count);
        for (std::size_t i = 0; i < count; ++i)
            pairs[i] = {host_keys[i], host_values[i]};
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) {
            return left.first < right.first;
        });
        for (std::size_t i = 0; i < count; ++i)
        {
            host_keys[i] = pairs[i].first;
            host_values[i] = pairs[i].second;
        }
        queue.memcpy(keys, host_keys.data(), count * sizeof(Key)).wait_and_throw();
        queue.memcpy(values, host_values.data(), count * sizeof(Value)).wait_and_throw();
        return;
    }
    if (!queue.is_in_order())
        space.fence("stable sort inputs");
    auto policy = oneapi::dpl::execution::make_device_policy(queue);
    oneapi::dpl::stable_sort_by_key(policy, keys, keys + count, values);
}

template<class Key, class Row>
struct voxel_sort_workspace
{
    void reserve(Key*, Key*, Row*, Row*, std::size_t, int) {}
    constexpr std::size_t bytes() const { return 0; }

    void sort(const ExecutionSpace& space, Key*& keys, Key*, Row*& rows, Row*&,
              std::size_t count, int)
    {
        stable_sort_by_key(space, keys, rows, count);
    }
};
} // namespace BioFVM::gpu
