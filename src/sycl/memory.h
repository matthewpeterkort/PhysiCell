#pragma once

#include "runtime.h"
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

namespace BioFVM
{
namespace vm = sycl::ext::oneapi::experimental;

using CUdeviceptr = std::uintptr_t;
struct CUmemAccessDesc
{
    struct { int id; } location;
};

inline std::size_t page_granularity(int ordinal)
{
    const auto& q = intel_gpu::queues().at(ordinal);
    if (!q.get_device().has(sycl::aspect::ext_oneapi_virtual_mem))
        return 0;
    return vm::get_mem_granularity(q.get_device(), q.get_context(), vm::granularity_mode::minimum);
}

inline void map_device_pages(CUdeviceptr address, std::size_t bytes, int ordinal)
{
    vm::physical_mem pages(intel_gpu::queues().at(ordinal), bytes);
    pages.map(address, bytes, vm::address_access_mode::read_write);
}

inline void reserve_pages(CUdeviceptr& address, std::size_t bytes)
{
    address = vm::reserve_virtual_mem(bytes, intel_gpu::queue().get_context());
}

inline void release_pages(CUdeviceptr address, std::size_t bytes) noexcept
{
    try
    {
        vm::free_virtual_mem(address, bytes, intel_gpu::queue().get_context());
    }
    catch (const sycl::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
}

inline void unmap_pages(CUdeviceptr address, std::size_t bytes)
{
    vm::unmap(reinterpret_cast<void*>(address), bytes, intel_gpu::queue().get_context());
}

inline void discard_pages(CUdeviceptr address, std::size_t bytes) noexcept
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
