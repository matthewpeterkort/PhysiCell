#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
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
extern thread_local const ExecutionSpace* peer_execution;
inline ExecutionSpace execution()
{
    return peer_execution ? *peer_execution : ExecutionSpace{};
}

template<class Space, class Byte>
auto byte_view(Byte* data, std::size_t bytes)
{
    return Kokkos::View<Byte*, Space, Kokkos::MemoryUnmanaged>(data, bytes);
}

inline void download_bytes(void* host, const void* device, std::size_t bytes)
{
    auto space = execution();
    Kokkos::deep_copy(space, byte_view<Kokkos::HostSpace>(static_cast<unsigned char*>(host), bytes),
                      byte_view<DeviceSpace>(static_cast<const unsigned char*>(device), bytes));
    space.fence("host readback");
}

inline void upload_bytes(void* device, const void* host, std::size_t bytes)
{
    auto space = execution();
    Kokkos::deep_copy(space, byte_view<DeviceSpace>(static_cast<unsigned char*>(device), bytes),
                      byte_view<Kokkos::HostSpace>(static_cast<const unsigned char*>(host), bytes));
    space.fence("release host input");
}

inline void copy_device(void* destination, const void* source, std::size_t bytes)
{
    Kokkos::deep_copy(execution(), byte_view<DeviceSpace>(static_cast<unsigned char*>(destination), bytes),
                      byte_view<DeviceSpace>(static_cast<const unsigned char*>(source), bytes));
}

inline void fill_bytes(void* destination, unsigned char value, std::size_t bytes)
{
    Kokkos::deep_copy(execution(), byte_view<DeviceSpace>(static_cast<unsigned char*>(destination), bytes), value);
}

// Device-scope atomics do not synchronize writers on separate GPUs.
template<class T>
KOKKOS_FUNCTION T exchange_slot(T* address, T value, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
        return atomicExch_system(address, value);
#elif defined(__SYCL_DEVICE_ONLY__)
    if (distributed)
        return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                sycl::access::address_space::global_space>(*address).exchange(value);
#endif
    return Kokkos::atomic_exchange(address, value);
}
template<class T>
KOKKOS_FUNCTION void set_bits(T* address, T bits, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
    {
        atomicOr_system(address, bits);
        return;
    }
#elif defined(__SYCL_DEVICE_ONLY__)
    if (distributed)
    {
        sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>(*address).fetch_or(bits);
        return;
    }
#endif
    Kokkos::atomic_fetch_or(address, bits);
}
template<class T>
KOKKOS_FUNCTION void claim_minimum(T* address, T value, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
    {
        atomicMin_system(address, value);
        return;
    }
#elif defined(__SYCL_DEVICE_ONLY__)
    if (distributed)
    {
        sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>(*address).fetch_min(value);
        return;
    }
#endif
    Kokkos::atomic_fetch_min(address, value);
}
template<class T>
KOKKOS_FUNCTION void raise_maximum(T* address, T value, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
    {
        atomicMax_system(address, value);
        return;
    }
#elif defined(__SYCL_DEVICE_ONLY__)
    if (distributed)
    {
        sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>(*address).fetch_max(value);
        return;
    }
#endif
    Kokkos::atomic_fetch_max(address, value);
}
} // namespace BioFVM
