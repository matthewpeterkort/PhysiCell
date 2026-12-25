#pragma once

#include <Kokkos_Core.hpp>

namespace BioFVM
{
template<class T>
using system_atomic = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                       sycl::access::address_space::global_space>;

// Device-scope atomics do not synchronize writers on separate GPUs.
template<class T>
KOKKOS_FUNCTION T exchange_slot(T* address, T value, bool distributed)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (distributed)
        return system_atomic<T>(*address).exchange(value);
#endif
    return Kokkos::atomic_exchange(address, value);
}

template<class T>
KOKKOS_FUNCTION void set_bits(T* address, T bits, bool distributed)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (distributed)
    {
        system_atomic<T>(*address).fetch_or(bits);
        return;
    }
#endif
    Kokkos::atomic_fetch_or(address, bits);
}

template<class T>
KOKKOS_FUNCTION void claim_minimum(T* address, T value, bool distributed)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (distributed)
    {
        system_atomic<T>(*address).fetch_min(value);
        return;
    }
#endif
    Kokkos::atomic_fetch_min(address, value);
}

template<class T>
KOKKOS_FUNCTION void accumulate(T* address, T value, bool distributed)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (distributed)
    {
        system_atomic<T>(*address).fetch_add(value);
        return;
    }
#endif
    Kokkos::atomic_add(address, value);
}

template<class T>
KOKKOS_FUNCTION void raise_maximum(T* address, T value, bool distributed)
{
#ifdef __SYCL_DEVICE_ONLY__
    if (distributed)
    {
        system_atomic<T>(*address).fetch_max(value);
        return;
    }
#endif
    Kokkos::atomic_fetch_max(address, value);
}
} // namespace BioFVM
