#pragma once

#include "../execution.cuh"
#ifdef KOKKOS_ENABLE_SYCL
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

namespace BioFVM
{
inline sycl::queue device_queue(int ordinal)
{
    const auto& primary = execution().sycl_queue();
    const auto context = primary.get_context();
    return sycl::queue(context, context.get_devices().at(ordinal), sycl::property::queue::in_order{});
}
namespace vm = sycl::ext::oneapi::experimental;

using device_address = std::uintptr_t;
struct page_access
{
    struct { int id; } location;
};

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
    address = vm::reserve_virtual_mem(bytes, execution().sycl_queue().get_context());
}

inline void release_pages(device_address address, std::size_t bytes) noexcept
{
    try
    {
        vm::free_virtual_mem(address, bytes, execution().sycl_queue().get_context());
    }
    catch (const sycl::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
}

inline void unmap_pages(device_address address, std::size_t bytes)
{
    vm::unmap(reinterpret_cast<void*>(address), bytes, execution().sycl_queue().get_context());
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

#elif defined(KOKKOS_ENABLE_CUDA)
#include <cuda.h>

#include <cstddef>
#include <new>
#include <stdexcept>
#include <string>

namespace BioFVM
{
using device_address = CUdeviceptr;
using page_access = CUmemAccessDesc;

inline void check_driver(CUresult result, const char* operation)
{
    if (result == CUDA_SUCCESS)
        return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string("CUDA ") + operation + " failed: " +
                             (message ? message : "unknown driver error"));
}

inline CUmemAllocationProp device_memory_properties(int ordinal)
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, ordinal};
    return prop;
}

// Once mapped, the virtual address owns the reference to the physical pages.
inline void map_device_pages(CUdeviceptr address, std::size_t bytes, int ordinal)
{
    const auto prop = device_memory_properties(ordinal);
    CUmemGenericAllocationHandle allocation{};
    const auto status = cuMemCreate(&allocation, bytes, &prop, 0);
    if (status == CUDA_ERROR_OUT_OF_MEMORY)
        throw std::bad_alloc();
    check_driver(status, "create device pages");
    const auto mapped = cuMemMap(address, bytes, 0, allocation, 0);
    (void)cuMemRelease(allocation);
    check_driver(mapped, "map device pages");
}
inline std::size_t page_granularity(int ordinal)
{
    int supported = 0;
    check_driver(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                      ordinal), "query virtual memory capability");
    if (!supported)
        return 0;
    const auto prop = device_memory_properties(ordinal);
    std::size_t page = 0;
    check_driver(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "query allocation granularity");
    return page;
}

inline void reserve_pages(CUdeviceptr& address, std::size_t bytes)
{
    check_driver(cuMemAddressReserve(&address, bytes, 0, 0, 0), "reserve address range");
}

inline void release_pages(CUdeviceptr address, std::size_t bytes)
{
    (void)cuMemAddressFree(address, bytes);
}

inline void unmap_pages(CUdeviceptr address, std::size_t bytes)
{
    check_driver(cuMemUnmap(address, bytes), "release unused cell pages");
}
inline void discard_pages(CUdeviceptr address, std::size_t bytes) noexcept
{
    (void)cuMemUnmap(address, bytes);
}
} // namespace BioFVM
#endif
