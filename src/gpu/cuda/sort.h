#pragma once

#include "gpu/cuda/error.h"
#include "gpu/device_buffer.h"
#include <cub/device/device_radix_sort.cuh>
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

template<class Key, class Row>
class voxel_sort_workspace
{
    device_buffer<unsigned char> scratch;

public:
    void reserve(Key* keys, Key* other_keys, Row* rows, Row* other_rows,
                 std::size_t capacity, int bits)
    {
        if (capacity < 2)
            return;
        cub::DoubleBuffer<Key> key_buffers(keys, other_keys);
        cub::DoubleBuffer<Row> row_buffers(rows, other_rows);
        std::size_t bytes = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, key_buffers, row_buffers, capacity, 0, bits));
        scratch.reserve(bytes);
    }

    std::size_t bytes() const { return scratch.capacity(); }

    void sort(const ExecutionSpace& space, Key*& keys, Key* other_keys, Row*& rows, Row*& other_rows,
              std::size_t count, int bits)
    {
        if (count < 2)
            return;
        cub::DoubleBuffer<Key> key_buffers(keys, other_keys);
        cub::DoubleBuffer<Row> row_buffers(rows, other_rows);
        auto bytes = scratch.capacity();
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.data(), bytes, key_buffers, row_buffers,
                                                  count, 0, bits, space.cuda_stream()));
        keys = key_buffers.Current();
        rows = row_buffers.Current();
        other_rows = row_buffers.Alternate();
    }
};
} // namespace BioFVM::gpu
