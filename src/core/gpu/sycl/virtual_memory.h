#pragma once

#include "gpu/execution.h"
#include <bit>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

namespace BioFVM
{
inline sycl::queue device_queue(int ordinal)
{
    const auto primary = ExecutionSpace{}.sycl_queue();
    const auto context = primary.get_context();
    return sycl::queue(context, context.get_devices().at(ordinal), sycl::property::queue::in_order{});
}
namespace vm = sycl::ext::oneapi::experimental;

using device_address = std::uintptr_t;

inline std::size_t page_granularity(int ordinal)
{
    const auto& q = device_queue(ordinal);
    if (!q.get_device().has(sycl::aspect::ext_oneapi_virtual_mem))
        return 0;
    const auto context = q.get_context();
    return std::lcm(vm::get_mem_granularity(q.get_device(), context, vm::granularity_mode::minimum),
                    vm::get_mem_granularity(context, vm::granularity_mode::minimum));
}

inline void reserve_pages(device_address& address, std::size_t bytes)
{
    address = vm::reserve_virtual_mem(bytes, ExecutionSpace{}.sycl_queue().get_context());
}

inline void release_pages(device_address address, std::size_t bytes) noexcept
{
    try
    {
        vm::free_virtual_mem(address, bytes, ExecutionSpace{}.sycl_queue().get_context());
    }
    catch (const sycl::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
}

class page_mappings
{
    // SYCL requires a live physical allocation and a separate unmap for every mapping.
    std::map<device_address, vm::physical_mem> mapped;

    void attach(device_address address, std::size_t bytes, const sycl::queue& queue)
    {
        const auto [entry, inserted] = mapped.try_emplace(address, queue, bytes);
        if (!inserted)
            throw std::logic_error("GPU address already mapped");
        try
        {
            entry->second.map(address, bytes, vm::address_access_mode::read_write);
        }
        catch (...)
        {
            mapped.erase(entry);
            throw;
        }
    }

public:
    void map(device_address address, std::size_t bytes, int ordinal)
    {
        const auto queue = device_queue(ordinal);
        const auto page = vm::get_mem_granularity(queue.get_device(), queue.get_context(),
                                                  vm::granularity_mode::minimum);
        if (!page || address % page || bytes % page)
            throw std::logic_error("Unaligned GPU page range");
        std::size_t offset = 0;
        try
        {
            // Level Zero may raise the required alignment with allocation size.
            // Both the start and length must respect the larger page size.
            while (offset < bytes)
            {
                const auto largest = std::bit_floor((bytes - offset) / page) * page;
                const auto chunk = std::gcd(address + offset, largest);
                attach(address + offset, chunk, queue);
                offset += chunk;
            }
        }
        catch (...)
        {
            discard(address, offset);
            throw;
        }
    }

    void unmap(device_address address, std::size_t bytes)
    {
        auto it = mapped.lower_bound(address);
        while (it != mapped.end() && it->first - address < bytes)
        {
            vm::unmap(reinterpret_cast<void*>(it->first), it->second.size(), it->second.get_context());
            it = mapped.erase(it);
        }
    }

    void discard(device_address address, std::size_t bytes) noexcept
    {
        try
        {
            unmap(address, bytes);
        }
        catch (const sycl::exception& error)
        {
            std::cerr << error.what() << '\n';
        }
    }
};

} // namespace BioFVM
