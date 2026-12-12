#include "device_group.cuh"

#include <cuda.h>

#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace BioFVM
{
namespace
{
void check_driver(CUresult result, const char* operation)
{
    if (result == CUDA_SUCCESS)
        return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string("CUDA ") + operation + " failed: " +
                             (message ? message : "unknown driver error"));
}

CUmemAllocationProp properties(int ordinal)
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, ordinal};
    return prop;
}

void require_access(int reader, int owner)
{
    int access = 0, native = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access, reader, owner));
    CUDA_CHECK(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, reader, owner));
    if (!access || !native)
        throw std::runtime_error("GPUs " + std::to_string(reader) + " and " + std::to_string(owner) +
            " need direct peer access and native peer atomics. Select a connected group with CUDA_VISIBLE_DEVICES.");
}
} // namespace

device_group::device_group(unsigned int count)
{
    if (!count)
        throw std::invalid_argument("CUDA device count must be positive");
    if (count == 1)
    {
        devices.push_back({0});
        return;
    }
    try
    {
        initialize(count);
    }
    catch (...)
    {
        release();
        throw;
    }
}

void device_group::initialize(unsigned int count)
{
    int visible = 0, primary = 0;
    CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (count > static_cast<unsigned int>(visible))
        throw std::invalid_argument("Requested " + std::to_string(count) +
            " GPUs but only " + std::to_string(visible) + " are visible");
    CUDA_CHECK(cudaGetDevice(&primary));
    devices.reserve(count);
    devices.push_back({primary});
    for (int ordinal = 0; size() < count; ++ordinal)
        if (ordinal != primary)
            devices.push_back({ordinal});

    page_bytes = 1;
    for (const auto& device : devices)
    {
        for (const auto& other : devices)
            if (device.ordinal != other.ordinal)
                require_access(device.ordinal, other.ordinal);
        int vmm = 0;
        check_driver(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                          device.ordinal), "query virtual memory capability");
        if (!vmm)
            throw std::runtime_error("Multi-GPU storage requires CUDA virtual memory management");
        std::size_t minimum = 0;
        const auto prop = properties(device.ordinal);
        check_driver(cuMemGetAllocationGranularity(&minimum, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                     "query allocation granularity");
        page_bytes = std::lcm(page_bytes, minimum);
    }

    for (auto& device : devices)
    {
        CUDA_CHECK(cudaSetDevice(device.ordinal));
        CUDA_CHECK(cudaEventCreateWithFlags(&device.ready, cudaEventDisableTiming));
        if (device.ordinal == primary)
            continue;
        // Small read-only tables and the event control record live on the
        // primary. VMM grants access to the distributed arrays separately.
        const auto status = cudaDeviceEnablePeerAccess(primary, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            (void)cudaGetLastError();
        else
        {
            CUDA_CHECK(status);
            device.enabled_peer = true;
        }
    }
    CUDA_CHECK(cudaSetDevice(primary));
}

void device_group::drain() noexcept
{
    for (auto it = devices.rbegin(); it != devices.rend(); ++it)
        if (it->ready && cudaSetDevice(it->ordinal) == cudaSuccess)
            (void)cudaDeviceSynchronize();
}

void device_group::release() noexcept
{
    if (!multiple())
        return;
    const auto primary = devices.front().ordinal;
    for (auto it = devices.rbegin(); it != devices.rend(); ++it)
    {
        if (!it->ready || cudaSetDevice(it->ordinal) != cudaSuccess)
            continue;
        (void)cudaEventDestroy(it->ready);
        if (it->enabled_peer)
            (void)cudaDeviceDisablePeerAccess(primary);
    }
    (void)cudaSetDevice(primary);
}

std::size_t device_group::stripe_size(std::size_t bytes) const
{
    const auto unit = page_bytes * size();
    if (!multiple() || bytes < unit)
        return 0;
    if (bytes > std::numeric_limits<std::size_t>::max() - (unit - 1))
        throw std::length_error("Distributed CUDA allocation is too large");
    return ((bytes + unit - 1) / unit) * page_bytes;
}

void* device_group::map(std::size_t stripe)
{
    const auto bytes = stripe * size();
    std::vector<CUmemAccessDesc> access;
    for (const auto& device : devices)
        access.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, device.ordinal}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    CUdeviceptr base = 0;
    check_driver(cuMemAddressReserve(&base, bytes, 0, 0, 0), "reserve address range");
    std::size_t mapped = 0;
    try
    {
        for (const auto& device : devices)
        {
            const auto prop = properties(device.ordinal);
            CUmemGenericAllocationHandle physical{};
            const auto status = cuMemCreate(&physical, stripe, &prop, 0);
            if (status == CUDA_ERROR_OUT_OF_MEMORY)
                throw std::bad_alloc();
            check_driver(status, "create device stripe");
            const auto result = cuMemMap(base + mapped, stripe, 0, physical, 0);
            // The mapping owns its reference after a successful map.
            (void)cuMemRelease(physical);
            check_driver(result, "map device stripe");
            mapped += stripe;
        }
        check_driver(cuMemSetAccess(base, bytes, access.data(), access.size()), "grant peer access");
    }
    catch (...)
    {
        for (std::size_t i = 0; i < mapped; i += stripe)
            (void)cuMemUnmap(base + i, stripe);
        (void)cuMemAddressFree(base, bytes);
        throw;
    }
    mapped_per_device += stripe;
    peak_mapped = std::max(peak_mapped, mapped_per_device);
    return reinterpret_cast<void*>(base);
}

void device_group::unmap(void* ptr, std::size_t stripe) noexcept
{
    // Driver unmap does not wait for work queued in the runtime. The
    // primary stream joins every peer before it can release this storage.
    (void)cudaDeviceSynchronize();
    const auto base = reinterpret_cast<CUdeviceptr>(ptr);
    for (std::size_t i = 0; i < size(); ++i)
        (void)cuMemUnmap(base + i * stripe, stripe);
    (void)cuMemAddressFree(base, stripe * size());
    mapped_per_device -= stripe;
}

void device_group::report() const
{
    if (multiple())
        for (const auto& device : devices)
            std::clog << "CUDA device " << device.ordinal << " blocks " << device.blocks
                      << " mapped bytes " << peak_mapped << '\n';
}
} // namespace BioFVM
