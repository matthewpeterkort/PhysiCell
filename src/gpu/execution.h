#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace BioFVM
{
using ExecutionSpace = Kokkos::DefaultExecutionSpace;
#if defined(PHYSICELL_EXPECT_cuda)
static_assert(std::is_same_v<ExecutionSpace, Kokkos::Cuda>);
#elif defined(PHYSICELL_EXPECT_sycl)
static_assert(std::is_same_v<ExecutionSpace, Kokkos::SYCL>);
#else
#error "Select a CUDA or SYCL execution space"
#endif
using DeviceSpace = ExecutionSpace::memory_space;
using RowRange = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

void initialize_execution();

template<class Space, class Byte>
auto byte_view(Byte* data, std::size_t bytes)
{
    return Kokkos::View<Byte*, Space, Kokkos::MemoryUnmanaged>(data, bytes);
}

inline void download_bytes(void* host, const void* device, std::size_t bytes)
{
    const ExecutionSpace space;
    Kokkos::deep_copy(space, byte_view<Kokkos::HostSpace>(static_cast<unsigned char*>(host), bytes),
                      byte_view<DeviceSpace>(static_cast<const unsigned char*>(device), bytes));
    space.fence("host readback");
}

inline void upload_bytes(void* device, const void* host, std::size_t bytes)
{
    const ExecutionSpace space;
    Kokkos::deep_copy(space, byte_view<DeviceSpace>(static_cast<unsigned char*>(device), bytes),
                      byte_view<Kokkos::HostSpace>(static_cast<const unsigned char*>(host), bytes));
    space.fence("release host input");
}

inline void copy_device(void* destination, const void* source, std::size_t bytes)
{
    Kokkos::deep_copy(ExecutionSpace{}, byte_view<DeviceSpace>(static_cast<unsigned char*>(destination), bytes),
                      byte_view<DeviceSpace>(static_cast<const unsigned char*>(source), bytes));
}

inline void fill_bytes(void* destination, unsigned char value, std::size_t bytes)
{
    Kokkos::deep_copy(ExecutionSpace{}, byte_view<DeviceSpace>(static_cast<unsigned char*>(destination), bytes), value);
}
} // namespace BioFVM

#if defined(KOKKOS_ENABLE_CUDA)
#include "gpu/cuda/atomics.h"
#elif defined(KOKKOS_ENABLE_SYCL)
#include "gpu/sycl/atomics.h"
#endif
