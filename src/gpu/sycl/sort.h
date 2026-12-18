#pragma once

#include "gpu/execution.h"
#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>

namespace BioFVM::gpu
{
template<class Key, class Value>
void stable_sort_by_key(const ExecutionSpace& space, Key* keys, Value* values, std::size_t count)
{
    if (count < 2)
        return;
    if (!space.sycl_queue().is_in_order())
        space.fence("stable sort inputs");
    auto policy = oneapi::dpl::execution::make_device_policy(space.sycl_queue());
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
