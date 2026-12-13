#pragma once

#include <cuda.h>

#include <cstddef>
#include <new>
#include <stdexcept>
#include <string>

namespace BioFVM
{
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
} // namespace BioFVM
