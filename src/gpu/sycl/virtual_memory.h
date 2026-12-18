#pragma once

#include "gpu/execution.h"
#include <iostream>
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
    return vm::get_mem_granularity(q.get_device(), q.get_context(), vm::granularity_mode::minimum);
}

inline void map_device_pages(device_address address, std::size_t bytes, int ordinal)
{
    vm::physical_mem pages(device_queue(ordinal), bytes);
    pages.map(address, bytes, vm::address_access_mode::read_write);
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

inline void unmap_pages(device_address address, std::size_t bytes)
{
    vm::unmap(reinterpret_cast<void*>(address), bytes, ExecutionSpace{}.sycl_queue().get_context());
}

inline void discard_pages(device_address address, std::size_t bytes) noexcept
{
    try
    {
        unmap_pages(address, bytes);
    }
    catch (const sycl::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
}

} // namespace BioFVM
