#pragma once

#include <cuda.h>

#include <cstddef>
#include <new>
#include <stdexcept>
#include <string>

namespace BioFVM
{
using device_address = CUdeviceptr;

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
struct page_mappings
{
    static void map(device_address address, std::size_t bytes, int ordinal);
    static void unmap(device_address address, std::size_t bytes);
    static void discard(device_address address, std::size_t bytes) noexcept;
};

inline void page_mappings::map(device_address address, std::size_t bytes, int ordinal)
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

inline void page_mappings::unmap(device_address address, std::size_t bytes)
{
    check_driver(cuMemUnmap(address, bytes), "release unused cell pages");
}
inline void page_mappings::discard(device_address address, std::size_t bytes) noexcept
{
    (void)cuMemUnmap(address, bytes);
}
} // namespace BioFVM
