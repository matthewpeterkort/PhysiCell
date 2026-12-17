#pragma once

#include "gpu/execution.h"
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

namespace BioFVM::gpu
{
template<class Key, class Value>
void stable_sort_by_key(const ExecutionSpace& space, Key* keys, Value* values, std::size_t count)
{
    if (count < 2)
        return;
    thrust::stable_sort_by_key(thrust::cuda::par_nosync.on(space.cuda_stream()), keys, keys + count, values);
}
} // namespace BioFVM::gpu
