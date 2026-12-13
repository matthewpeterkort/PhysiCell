#pragma once

#include "../cell.h"
#include "../device_buffer.cuh"
#include "../multi_gpu/stripes.h"
#include "../multi_gpu/virtual_memory.cuh"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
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
        std::vector<std::size_t> stripes;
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
    std::vector<CUmemAccessDesc> access;
    cell_slot capacity = 0, backed = 0, peak_rows = 0;
    cell_slot initial_rows = 0;
    std::size_t batch = 65'536;
    std::size_t reclaimed = 0, peak_bytes = 0;
    bool trace = false;

    std::size_t page_aligned(std::size_t bytes) const
    {
        if (bytes > std::numeric_limits<std::size_t>::max() - (page - 1))
            throw std::length_error("Cell column exceeds CUDA address space");
        return ((bytes + page - 1) / page) * page;
    }

    static std::size_t to_size(cell_slot rows)
    {
        if constexpr (sizeof(cell_slot) > sizeof(std::size_t))
            if (rows > std::numeric_limits<std::size_t>::max())
                throw std::length_error("Cell rows exceed size_t");
        return static_cast<std::size_t>(rows);
    }

    static std::size_t row_bytes(cell_slot rows, std::size_t stride)
    {
        const auto count = to_size(rows);
        if (stride && count > std::numeric_limits<std::size_t>::max() / stride)
            throw std::length_error("Cell column exceeds CUDA address space");
        return count * stride;
    }

    std::size_t needed(const region& column, cell_slot rows) const
    {
        return std::min(column.reserved, page_aligned(row_bytes(rows, column.stride)));
    }

    void extend(region& column, cell_slot rows)
    {
        const auto end = needed(column, rows);
        if (column.stride && batch > std::numeric_limits<std::size_t>::max() / column.stride)
            throw std::length_error("Cell mapping batch exceeds CUDA address space");
        const auto chunk = page_aligned(batch * column.stride);
        while (column.mapped < end)
        {
            // Preserve the same physical owners as a fully backed column.
            // Each mapping can later be unmapped independently of its prefix.
            const auto [rank, left] = locate_stripe(column.stripes, devices.size(), column.mapped, end);
            const auto length = std::min(chunk, left);
            const auto address = column.base + column.mapped;
            column.segments.push_back(length);
            try
            {
                map_device_pages(address, length, access[rank].location.id);
            }
            catch (...)
            {
                column.segments.pop_back();
                throw;
            }
            column.mapped += length;
            check_driver(cuMemSetAccess(address, length, access.data(), access.size()), "grant cell column access");
        }
    }

    void trim(region& column, cell_slot rows)
    {
        const auto keep = needed(column, rows);
        while (!column.segments.empty())
        {
            const auto length = column.segments.back();
            const auto start = column.mapped - length;
            if (start < keep)
                break;
            check_driver(cuMemUnmap(column.base + start, length), "release unused cell pages");
            column.segments.pop_back();
            column.mapped = start;
            reclaimed += length;
        }
    }

    std::size_t mapped_bytes() const
    {
        std::size_t result = 0;
        for (const auto& column : ranges)
            result += column.mapped;
        return result;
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

    void configure(cell_slot slots, cell_slot count, bool dynamic, bool report_phases)
    {
        capacity = slots;
        trace = report_phases;
        if (!dynamic || slots < 2 * batch)
            return;
        access = devices.memory_access();
        page = devices.page_size();
        if (!devices.multiple())
        {
            const auto ordinal = access.front().location.id;
            int supported = 0;
            check_driver(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                              ordinal), "query cell column paging");
            if (!supported)
                return;
            const auto prop = device_memory_properties(ordinal);
            check_driver(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                         "query device page size");
        }
        // Bound the number of driver mappings for very large reservations.
        batch = std::max(batch, std::bit_floor(static_cast<std::size_t>(slots) / devices.size() / 32));
        if (devices.multiple() && count < slots && count / devices.size() >= minimum_rows_per_device)
            initial_rows = count;
        resize(count, 0);
    }

    cell_slot occupied_rows() const noexcept { return initial_rows; }
    cell_slot row_limit() const noexcept { return page ? backed : capacity; }
    bool paged() const noexcept { return page != 0; }

    // The caller has read the population count after the primary stream
    // joined prior work. Retain the previous contact graph until replaced.
    void resize(cell_slot count, cell_slot protected_rows)
    {
        if (count > capacity || protected_rows > backed)
            throw std::length_error("Cell count exceeds backed or reserved slots");
        peak_rows = std::max(peak_rows, count);
        const auto count_size = to_size(count);
        const auto capacity_size = to_size(capacity);
        const auto protected_size = to_size(protected_rows);
        const auto batches = count_size ? (count_size - 1) / batch + 2 : 1;
        const auto padded = batches > capacity_size / batch ? capacity_size : batches * batch;
        const auto rows = static_cast<cell_slot>(std::clamp(padded, protected_size, capacity_size));
        // Keep one spare batch and avoid repeated map/unmap at a boundary.
        if (rows <= backed && backed - rows < 2 * batch)
            return;
        if (rows > backed)
        {
            try
            {
                for (auto& column : ranges)
                    extend(column, rows);
            }
            catch (const std::bad_alloc&)
            {
                throw std::runtime_error("Insufficient GPU memory to back " + std::to_string(rows) +
                    " cell rows for " + std::to_string(count) + " cells. Reserved slots are virtual.");
            }
        }
        else
            for (auto& column : ranges)
                trim(column, rows);
        backed = rows;
        peak_bytes = std::max(peak_bytes, mapped_bytes());
        if (trace && !ranges.empty())
            std::clog << "CUDA cell pages count " << count << " retained " << protected_rows
                      << " backed_rows " << backed << " mapped_bytes " << mapped_bytes()
                      << " released_bytes " << reclaimed << '\n';
    }

    template<class T>
    T* allocate(cell_slot slots, bool on_host = false, std::size_t width = 1)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!slots || !width)
            return nullptr;
        const auto row_count = to_size(slots);
        if (width > std::numeric_limits<std::size_t>::max() / row_count / sizeof(T))
            throw std::length_error("Cell column size overflows size_t");
        const auto bytes = row_count * width * sizeof(T);
        if (on_host)
            return static_cast<T*>(map_host(bytes));
        if (page)
        {
            auto& column = ranges.emplace_back();
            column.reserved = page_aligned(bytes);
            column.stride = width * sizeof(T);
            const auto prefix = row_bytes(std::min(slots, initial_rows), column.stride);
            column.stripes = memory_stripes(devices.stripe_size(bytes), devices.stripe_size(prefix));
            if (column.stripes.empty())
                column.stripes.push_back(column.reserved);
            check_driver(cuMemAddressReserve(&column.base, column.reserved, 0, 0, 0), "reserve cell column");
            extend(column, backed);
            peak_bytes += column.mapped;
            return reinterpret_cast<T*>(column.base);
        }
        auto& buffer = fixed.emplace_back();
        buffer.distribute(devices);
        buffer.reserve(bytes);
        return reinterpret_cast<T*>(buffer.data());
    }

    // Optional scratch on one GPU must leave space for all unbacked cell pages.
    std::size_t free_after_growth() const
    {
        auto available = devices.free_bytes(0);
        for (const auto& column : ranges)
            available -= std::min(available, column.reserved - column.mapped);
        return available;
    }

    // A virtual reservation does not guarantee that all slots can be
    // populated. Check each owner after the fixed working set is allocated.
    void check_growth_budget() const
    {
        if (!paged() || backed == capacity)
            return;
        std::vector<std::size_t> remaining(devices.size());
        for (const auto& column : ranges)
            for (auto offset = column.mapped; offset < column.reserved;)
            {
                const auto [rank, length] = locate_stripe(column.stripes, devices.size(), offset, column.reserved);
                remaining[rank] += length;
                offset += length;
            }
        for (unsigned int rank = 0; rank < devices.size(); ++rank)
        {
            const auto extra = remaining[rank];
            const auto free = devices.free_bytes(rank);
            if (trace)
                std::clog << "CUDA growth device " << rank << " free_bytes " << free
                          << " unmapped_bytes " << extra << '\n';
            if (extra > free)
                std::cerr << "Warning: filling " << capacity << " reserved slots would need "
                          << extra << " more bytes on GPU " << rank << ", which has " << free
                          << " free. Growth may run out of GPU memory before slot capacity.\n";
        }
    }

    void report_peak() const
    {
        if (trace && paged())
            std::clog << "CUDA cell pages peak_rows " << peak_rows << " peak_bytes " << peak_bytes
                      << " final_bytes " << mapped_bytes() << " released_bytes " << reclaimed << '\n';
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
