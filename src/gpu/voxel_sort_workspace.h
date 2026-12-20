#pragma once

#include "device_buffer.h"

#include <cstddef>

namespace BioFVM::gpu
{
class voxel_sort_workspace
{
#if defined(KOKKOS_ENABLE_CUDA)
    device_buffer<unsigned char> scratch;
#endif

public:
    template<class Key, class Row>
    void reserve(Key* keys, Key* other_keys, Row* rows, Row* other_rows, std::size_t capacity, int bits);

    std::size_t bytes() const
    {
#if defined(KOKKOS_ENABLE_CUDA)
        return scratch.capacity();
#else
        return 0;
#endif
    }

    template<class Key, class Row>
    void sort(const ExecutionSpace& space, Key*& keys, Key* other_keys, Row*& rows, Row*& other_rows,
              std::size_t count, int bits);
};
} // namespace BioFVM::gpu
