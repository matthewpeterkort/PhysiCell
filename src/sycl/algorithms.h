#pragma once

#include "runtime.h"
#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>
#include <oneapi/dpl/numeric>

namespace intel_gpu
{
inline auto policy() { return oneapi::dpl::execution::make_device_policy(queue()); }

using oneapi::dpl::make_transform_iterator;
using std::make_reverse_iterator;
template<class T> auto make_counting_iterator(T start) { return oneapi::dpl::counting_iterator<T>(start); }
template<class T> auto device_pointer_cast(T* values) { return values; }
template<class T> void sort(T* start, T* end) { oneapi::dpl::sort(policy(), start, end); }

// The shared scheduler queries storage first, then passes a non-null pointer
// to execute. oneDPL manages its own scratch space. Reserve a byte to keep
// the two calls distinct, including for optional operations.
inline bool execute(void* storage, std::size_t& bytes)
{
    if (storage)
        return true;
    bytes = 1;
    return false;
}

struct DeviceScan
{
    template<class In, class Out>
    static auto ExclusiveSum(void* storage, std::size_t& bytes, In in, Out out, std::size_t n)
    {
        if (execute(storage, bytes) && n)
            oneapi::dpl::exclusive_scan(policy(), in, in + n, out, std::iter_value_t<Out>{});
        return BioFVM::cudaSuccess;
    }

    template<class In, class Out, class Operation>
    static auto InclusiveScan(void* storage, std::size_t& bytes, In in, Out out, Operation op, std::size_t n)
    {
        if (execute(storage, bytes) && n)
            oneapi::dpl::inclusive_scan(policy(), in, in + n, out, op);
        return BioFVM::cudaSuccess;
    }

    template<class In, class Out>
    static auto InclusiveSum(void* storage, std::size_t& bytes, In in, Out out, std::size_t n)
    {
        return InclusiveScan(storage, bytes, in, out, std::plus<>{}, n);
    }
};

struct DeviceSelect
{
    template<class In, class Out, class Size, class Predicate>
    static auto If(void* storage, std::size_t& bytes, In in, Out out, Size* count, std::size_t n, Predicate predicate)
    {
        if (execute(storage, bytes))
        {
            const Size selected = n ? oneapi::dpl::copy_if(policy(), in, in + n, out, predicate) - out : 0;
            queue().fill(count, selected, 1);
        }
        return BioFVM::cudaSuccess;
    }
};

struct DeviceReduce
{
    template<class T>
    static auto Max(void* storage, std::size_t& bytes, const T* in, T* out, std::size_t n)
    {
        if (execute(storage, bytes))
        {
            // Reach is nonnegative. Keep the result on the device.
            queue().fill(out, T{}, 1);
            queue().parallel_for(sycl::range<1>(n), sycl::reduction(out, sycl::maximum<T>{}),
                                 [=](sycl::id<1> i, auto& result) { result.combine(in[i]); });
        }
        return BioFVM::cudaSuccess;
    }
};

template<class T>
struct DoubleBuffer
{
    T* buffers[2];
    int selector = 0;
    DoubleBuffer(T* first, T* second) : buffers{first, second} {}
    T* Current() const { return buffers[selector]; }
    T* Alternate() const { return buffers[1 - selector]; }
};

struct DeviceRadixSort
{
    // The keys are unsigned IDs or voxel indices, with the largest value
    // reserved for inactive rows. Sorting the entire key preserves that order.
    template<class Key, class Value>
    static auto SortPairs(void* storage, std::size_t& bytes, DoubleBuffer<Key>& keys,
                          DoubleBuffer<Value>& values, std::size_t n, int, int)
    {
        if (execute(storage, bytes) && n)
            oneapi::dpl::stable_sort_by_key(policy(), keys.Current(), keys.Current() + n, values.Current());
        return BioFVM::cudaSuccess;
    }

    template<class Key, class Value>
    static auto SortPairs(void* storage, std::size_t& bytes, Key* in, Key* out,
                          Value* rows, Value* sorted, std::size_t n, int = 0, int = sizeof(Key) * 8)
    {
        if (execute(storage, bytes) && n)
        {
            queue().memcpy(out, in, sizeof(Key) * n);
            queue().memcpy(sorted, rows, sizeof(Value) * n);
            oneapi::dpl::stable_sort_by_key(policy(), out, out + n, sorted);
        }
        return BioFVM::cudaSuccess;
    }
};
} // namespace intel_gpu
