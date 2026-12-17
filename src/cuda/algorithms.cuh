#pragma once

#include "execution.cuh"

#ifdef KOKKOS_ENABLE_CUDA
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#elif defined(KOKKOS_ENABLE_SYCL)
#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#endif

namespace BioFVM
{
// Kokkos::sort_by_key does not guarantee stability. Equal keys must keep
// dense row order for secretion and actor ID order for damage accumulation.
template<class Key, class Value>
void stable_order(Key* keys, Value* values, std::size_t count)
{
    if (count < 2)
        return;
#ifdef KOKKOS_ENABLE_CUDA
    thrust::stable_sort_by_key(thrust::cuda::par_nosync.on(execution().cuda_stream()), keys, keys + count, values);
#elif defined(KOKKOS_ENABLE_SYCL)
    const auto space = execution();
    if (!space.sycl_queue().is_in_order())
        space.fence("stable sort inputs");
    auto policy = oneapi::dpl::execution::make_device_policy(space.sycl_queue());
    oneapi::dpl::stable_sort_by_key(policy, keys, keys + count, values);
#endif
}

template<class Key, class Value>
void order_events(const Key* input, Key* keys, const Value* slots, Value* ordered, std::size_t count)
{
    copy_device(keys, input, count * sizeof(Key));
    copy_device(ordered, slots, count * sizeof(Value));
    stable_order(keys, ordered, count);
}

template<class Value, class Count, class Predicate>
void select_rows(const Value* input, Value* selected, Count* count, std::size_t rows, Predicate keep)
{
    if (!rows)
    {
        fill_bytes(count, 0, sizeof(Count));
        return;
    }
    Kokkos::parallel_scan("select_rows", RowRange(execution(), 0, rows),
        KOKKOS_LAMBDA(std::size_t i, Count& offset, bool final) {
            const auto row = input ? input[i] : static_cast<Value>(i);
            if (keep(row))
            {
                if (final)
                    selected[offset] = row;
                ++offset;
            }
            if (final && i == rows - 1)
                *count = offset;
        });
}

template<class T>
void maximum_reach(const T* values, T* result, std::size_t count)
{
    Kokkos::View<T, DeviceSpace, Kokkos::MemoryUnmanaged> output(result);
    Kokkos::parallel_reduce("maximum_reach", RowRange(execution(), 0, count),
        KOKKOS_LAMBDA(std::size_t i, T& maximum) { maximum = Kokkos::max(maximum, values[i]); },
        Kokkos::Max<T, DeviceSpace>(output));
}
} // namespace BioFVM
