#pragma once

#include "parallel/device_group.cuh"
#include "parallel/stripes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace BioFVM
{
class pinned_snapshot_transfer
{
    static constexpr std::size_t max_bytes = 4 * 1024 * 1024;
    std::size_t capacity;
    void* staging = nullptr;

public:
    explicit pinned_snapshot_transfer(std::size_t bytes) : capacity(std::min(bytes, max_bytes))
    {
        CUDA_CHECK(cudaMallocHost(&staging, capacity));
    }
    pinned_snapshot_transfer(const pinned_snapshot_transfer&) = delete;
    pinned_snapshot_transfer& operator=(const pinned_snapshot_transfer&) = delete;
    ~pinned_snapshot_transfer() { cudaFreeHost(staging); }

    void download(void* destination, const void* source, std::size_t bytes) const
    {
        auto* output = static_cast<std::byte*>(destination);
        const auto* input = static_cast<const std::byte*>(source);
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto count = std::min(capacity, bytes - offset);
            CUDA_CHECK(cudaMemcpy(staging, input + offset, count, cudaMemcpyDeviceToHost));
            std::memcpy(output + offset, staging, count);
            offset += count;
        }
    }
};

// Device storage never grows implicitly. A larger allocation discards the
// old contents, so callers must refill or upload it before launching a kernel.
template<class T>
class device_buffer
{
    static_assert(std::is_trivially_copyable_v<T>);
    struct deleter
    {
        device_group* group = nullptr;
        std::vector<std::size_t> stripes;

        void operator()(T* ptr) const noexcept
        {
            if (!stripes.empty())
                group->unmap(ptr, stripes);
            else
                (void)cudaFree(ptr);
        }
    };
    std::unique_ptr<T, deleter> storage;
    std::size_t allocated = 0;

public:
    [[nodiscard]] T* data() const noexcept { return storage.get(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return storage ? allocated : 0; }

    void distribute(device_group& group)
    {
        if (storage)
            throw std::logic_error("Select device placement before reserving storage");
        storage.get_deleter().group = &group;
    }

    [[nodiscard]] cudaError_t try_reserve(std::size_t count, std::size_t occupied = 0)
    {
        if (count <= capacity())
            return cudaSuccess;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer size overflows size_t");
        auto& placement = storage.get_deleter();
        if (storage && placement.stripes.empty())
        {
            // Release scratch first to avoid a transient double allocation.
            CUDA_CHECK(cudaFree(storage.release()));
        }
        else
            storage.reset();
        const auto bytes = count * sizeof(T);
        placement.stripes.clear();
        if (placement.group)
        {
            const auto prefix = std::min(count, occupied) * sizeof(T);
            placement.stripes = memory_stripes(placement.group->stripe_size(bytes),
                                              placement.group->stripe_size(prefix));
        }
        if (!placement.stripes.empty())
        {
            try
            {
                storage.reset(static_cast<T*>(placement.group->map(placement.stripes)));
                allocated = count;
                return cudaSuccess;
            }
            catch (const std::bad_alloc&)
            {
                return cudaErrorMemoryAllocation;
            }
        }
        T* next = nullptr;
        const auto status = cudaMalloc(&next, bytes);
        if (status == cudaSuccess)
        {
            storage.reset(next);
            allocated = count;
        }
        return status;
    }

    // After a sort, reuse its virtual range as separately striped columns.
    // One contiguous range still serves the next sort.
    template<std::size_t N>
    std::array<T*, N> partition(const std::array<std::size_t, N>& lengths)
        requires (sizeof(T) == 1)
    {
        auto& layout = storage.get_deleter();
        if (!storage || !layout.group || layout.stripes.empty())
            throw std::logic_error("Scratch partition requires distributed storage");
        auto& group = *layout.group;
        auto& stripes = layout.stripes;
        const auto page = group.page_size();
        std::array<std::size_t, N> split{};
        std::size_t total = 0;
        bool resize = stripes.size() < N;
        for (std::size_t i = 0; i < N; ++i)
        {
            split[i] = std::max(group.stripe_size(lengths[i]), page);
            total += split[i];
            if (!resize && (split[i] > stripes[i] || split[i] <= stripes[i] / 2))
                resize = true;
        }
        if (resize)
        {
            const auto original = group.stripe_size(allocated);
            if (total > original)
                throw std::length_error("Column stripes exceed reserved GPU scratch");
            storage.reset();
            stripes.assign(split.begin(), split.end());
            if (total < original)
                stripes.push_back(original - total);
            try
            {
                storage.reset(static_cast<T*>(group.map(stripes)));
            }
            catch (const std::bad_alloc&)
            {
                throw std::runtime_error("Cannot redistribute " + std::to_string(allocated) +
                                         " bytes of GPU scratch for mechanics");
            }
        }
        std::array<T*, N> result{};
        auto* cursor = data();
        for (std::size_t i = 0; i < N; ++i)
        {
            result[i] = cursor;
            cursor += stripes[i] * group.size();
        }
        return result;
    }

    void reserve(std::size_t count, std::size_t occupied = 0)
    {
        const auto status = try_reserve(count, occupied);
        if (status != cudaSuccess)
        {
            const auto allocation = "cudaMalloc(" + std::to_string(count * sizeof(T)) + " bytes)";
            check_cuda(status, allocation.c_str(), __FILE__, __LINE__);
        }
    }

    const T* upload(std::span<const T> values)
    {
        reserve(values.size());
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(data(), values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        return data();
    }

    void download(std::span<T> values) const
    {
        if (values.size() > capacity())
            throw std::length_error("CUDA download exceeds buffer capacity");
        if (!values.empty())
            CUDA_CHECK(cudaMemcpy(values.data(), data(), values.size_bytes(), cudaMemcpyDeviceToHost));
    }
};

static_assert(!std::is_copy_constructible_v<device_buffer<double>>);
static_assert(std::is_nothrow_move_constructible_v<device_buffer<double>>);
} // namespace BioFVM
