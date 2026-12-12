#pragma once

#include "../device_buffer.cuh"
#include "../parallel/virtual_memory.cuh"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace BioFVM
{
// Kernels keep stable pointers for the lifetime of the population. Only the
// populated prefix needs physical device pages when births have a barrier.
class column_storage
{
    struct region
    {
        CUdeviceptr base{};
        std::size_t reserved{}, stride{}, mapped{};
        std::vector<std::size_t> segments;
    };

    struct unpin
    {
        void operator()(void* ptr) const noexcept { (void)cudaFreeHost(ptr); }
    };

    device_group& devices;
    std::vector<device_buffer<std::byte>> fixed;
    std::vector<std::unique_ptr<void, unpin>> pinned;
    std::vector<region> ranges;
    std::size_t pinned_bytes = 0;
    std::size_t page = 0;
    int ordinal = 0;
    unsigned int capacity = 0, backed = 0;
    static constexpr std::size_t batch = 65'536;

    std::size_t page_aligned(std::size_t bytes) const
    {
        if (bytes > std::numeric_limits<std::size_t>::max() - (page - 1))
            throw std::length_error("Cell column exceeds CUDA address space");
        return ((bytes + page - 1) / page) * page;
    }

    void extend(region& column, unsigned int rows)
    {
        const auto needed = std::min(column.reserved, page_aligned(rows * column.stride));
        if (needed <= column.mapped)
            return;
        const auto address = column.base + column.mapped;
        const auto length = needed - column.mapped;
        column.segments.push_back(length);
        try
        {
            map_device_pages(address, length, ordinal);
        }
        catch (...)
        {
            column.segments.pop_back();
            throw;
        }
        column.mapped = needed;
        const CUmemAccessDesc access{{CU_MEM_LOCATION_TYPE_DEVICE, ordinal}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        check_driver(cuMemSetAccess(address, length, &access, 1), "grant cell column access");
    }

    void* map_host(std::size_t bytes)
    {
        auto& owner = pinned.emplace_back();
        void* host = nullptr;
        CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        owner.reset(host);
        void* alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&alias, host, 0));
        if (host != alias)
            throw std::runtime_error("Mapped cell columns require unified virtual addressing");
        pinned_bytes += bytes;
        return alias;
    }

public:
    explicit column_storage(device_group& group) : devices(group) {}
    column_storage(const column_storage&) = delete;
    column_storage& operator=(const column_storage&) = delete;

    ~column_storage()
    {
        // The primary stream has joined all streams that can touch these columns.
        if (!ranges.empty() || !pinned.empty())
            (void)cudaDeviceSynchronize();
        for (const auto& column : ranges)
        {
            auto address = column.base;
            for (const auto length : column.segments)
            {
                (void)cuMemUnmap(address, length);
                address += length;
            }
            if (column.base)
                (void)cuMemAddressFree(column.base, column.reserved);
        }
    }

    void configure(unsigned int slots, unsigned int count, bool independent_births)
    {
        capacity = slots;
        if (!independent_births || devices.multiple() || slots - count < 2 * batch)
            return;
        CUDA_CHECK(cudaGetDevice(&ordinal));
        int supported = 0;
        check_driver(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                          ordinal), "query cell column paging");
        if (!supported)
            return;
        const auto prop = device_memory_properties(ordinal);
        check_driver(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                     "query device page size");
        ensure_rows(count);
    }

    unsigned int row_limit() const noexcept { return page ? backed : capacity; }
    bool can_grow() const noexcept { return row_limit() < capacity; }

    // Reserve one extra batch. A burst of births can span any number of batches.
    // Never shrink while a previous mechanics observation may still reference rows.
    void ensure_rows(unsigned int count)
    {
        if (count > capacity)
            throw std::length_error("Cell count exceeds reserved slots");
        const auto rows = std::min<std::size_t>(capacity, ((count + batch - 1) / batch + 1) * batch);
        if (rows <= backed)
            return;
        for (auto& column : ranges)
            extend(column, static_cast<unsigned int>(rows));
        backed = static_cast<unsigned int>(rows);
    }

    template<class T>
    T* allocate(unsigned int slots, bool on_host = false, std::size_t width = 1)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!slots || !width)
            return nullptr;
        if (width > std::numeric_limits<std::size_t>::max() / slots / sizeof(T))
            throw std::length_error("Cell column size overflows size_t");
        const auto bytes = slots * width * sizeof(T);
        if (on_host)
            return static_cast<T*>(map_host(bytes));
        if (page && slots > backed)
        {
            auto& column = ranges.emplace_back();
            column.reserved = page_aligned(bytes);
            column.stride = width * sizeof(T);
            check_driver(cuMemAddressReserve(&column.base, column.reserved, 0, 0, 0), "reserve cell column");
            extend(column, backed);
            return reinterpret_cast<T*>(column.base);
        }
        auto& buffer = fixed.emplace_back();
        buffer.distribute(devices);
        buffer.reserve(bytes);
        return reinterpret_cast<T*>(buffer.data());
    }

    void report() const
    {
        std::size_t committed = 0, reserved = 0;
        for (const auto& column : ranges)
        {
            committed += column.mapped;
            reserved += column.reserved;
        }
        std::clog << "CUDA cell columns host_bytes " << pinned_bytes << " backed_rows " << backed
                  << " paged_bytes " << committed << " reserved_bytes " << reserved << '\n';
    }
};
} // namespace BioFVM
