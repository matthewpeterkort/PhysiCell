#pragma once

#include "gpu/multi_gpu/device_group.h"
#include "gpu/multi_gpu/stripes.h"

#include <algorithm>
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
    Kokkos::View<unsigned char*, Kokkos::SharedHostPinnedSpace> staging;

public:
    explicit pinned_snapshot_transfer(std::size_t bytes) : capacity(std::min(bytes, max_bytes))
    {
        staging = decltype(staging)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot"), capacity);
    }
    pinned_snapshot_transfer(const pinned_snapshot_transfer&) = delete;
    pinned_snapshot_transfer& operator=(const pinned_snapshot_transfer&) = delete;

    void download(void* destination, const void* source, std::size_t bytes) const
    {
        auto* output = static_cast<std::byte*>(destination);
        const auto* input = static_cast<const std::byte*>(source);
        for (std::size_t offset = 0; offset < bytes;)
        {
            const auto count = std::min(capacity, bytes - offset);
            download_bytes(staging.data(), input + offset, count);
            std::memcpy(output + offset, staging.data(), count);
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
    using Storage = Kokkos::View<T*, DeviceSpace>;
    Storage storage;
    struct striped_deleter
    {
        device_group* group = nullptr;
        std::vector<std::size_t> stripes;
        void operator()(T* ptr) const noexcept { group->unmap(ptr, stripes); }
    };
    std::unique_ptr<T, striped_deleter> mapped;
    std::size_t allocated = 0;

public:
    [[nodiscard]] T* data() const noexcept { return mapped ? mapped.get() : storage.data(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return data() ? allocated : 0; }

    void distribute(device_group& group)
    {
        if (data())
            throw std::logic_error("Select device placement before reserving storage");
        mapped.get_deleter().group = &group;
    }

    void reserve(std::size_t count, std::size_t occupied = 0, const ExecutionSpace& space = ExecutionSpace{})
    {
        if (count <= capacity())
            return;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("Device buffer size overflows size_t");
        storage = Storage{};
        mapped.reset();
        auto& placement = mapped.get_deleter();
        const auto bytes = count * sizeof(T);
        if (placement.group)
        {
            const auto prefix = std::min(count, occupied) * sizeof(T);
            placement.stripes = memory_stripes(placement.group->stripe_size(bytes),
                                              placement.group->stripe_size(prefix));
        }
        if (placement.stripes.empty())
        {
            try
            {
                storage = Storage(Kokkos::view_alloc(space, Kokkos::WithoutInitializing, "population"), count);
            }
            catch (const Kokkos::Experimental::BadAlloc&)
            {
                throw std::bad_alloc{};
            }
        }
        else
            mapped.reset(static_cast<T*>(placement.group->map(placement.stripes)));
        allocated = count;
    }

    void zero_bytes() const
    {
        if (capacity()) fill_bytes(data(), 0, capacity() * sizeof(T));
    }

    const T* upload(std::span<const T> values)
    {
        reserve(values.size());
        if (!values.empty())
            upload_bytes(data(), values.data(), values.size_bytes());
        return data();
    }

    void download(std::span<T> values) const
    {
        if (values.size() > capacity())
            throw std::length_error("CUDA download exceeds buffer capacity");
        if (!values.empty())
            download_bytes(values.data(), data(), values.size_bytes());
    }
};

static_assert(!std::is_copy_constructible_v<device_buffer<double>>);
static_assert(std::is_move_constructible_v<device_buffer<double>>);
} // namespace BioFVM
