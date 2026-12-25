#pragma once

#include <Kokkos_Core.hpp>

namespace BioFVM
{
// Device-scope atomics do not synchronize writers on separate GPUs.
template<class T>
KOKKOS_FUNCTION T exchange_slot(T* address, T value, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
        return atomicExch_system(address, value);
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
#endif
    Kokkos::atomic_fetch_min(address, value);
}

template<class T>
KOKKOS_FUNCTION void accumulate(T* address, T value, bool distributed)
{
#ifdef __CUDA_ARCH__
    if (distributed)
    {
        atomicAdd_system(address, value);
        return;
    }
#endif
    Kokkos::atomic_add(address, value);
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
#endif
    Kokkos::atomic_fetch_max(address, value);
}
} // namespace BioFVM
