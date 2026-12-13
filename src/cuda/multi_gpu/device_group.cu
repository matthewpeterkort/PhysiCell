#include "device_group.cuh"
#include "virtual_memory.cuh"

#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace BioFVM
{
namespace
{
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
        const auto prop = device_memory_properties(device.ordinal);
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

std::size_t device_group::free_bytes(unsigned int rank) const
{
    if (rank)
        CUDA_CHECK(cudaSetDevice(devices.at(rank).ordinal));
    std::size_t available = 0, total = 0;
    const auto result = cudaMemGetInfo(&available, &total);
    if (rank)
        CUDA_CHECK(cudaSetDevice(devices.front().ordinal));
    CUDA_CHECK(result);
    return available;
}

std::vector<CUmemAccessDesc> device_group::memory_access() const
{
    std::vector<CUmemAccessDesc> access;
    for (const auto& device : devices)
        access.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, device.ordinal}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    if (!multiple())
        CUDA_CHECK(cudaGetDevice(&access.front().location.id));
    return access;
}

namespace
{
void release_stripes(CUdeviceptr base, std::size_t mapped, std::span<const std::size_t> stripes,
                     unsigned int devices) noexcept
{
    std::size_t offset = 0;
    for (const auto stripe : stripes)
        for (unsigned int i = 0; i < devices && offset < mapped; ++i)
        {
            (void)cuMemUnmap(base + offset, stripe);
            offset += stripe;
        }
}
}

void* device_group::map(std::span<const std::size_t> stripes)
{
    const auto per_device = std::accumulate(stripes.begin(), stripes.end(), std::size_t{});
    const auto bytes = per_device * size();
    const auto access = memory_access();
    CUdeviceptr base = 0;
    check_driver(cuMemAddressReserve(&base, bytes, 0, 0, 0), "reserve address range");
    std::size_t mapped = 0;
    try
    {
        for (const auto stripe : stripes)
            for (const auto& device : devices)
            {
                map_device_pages(base + mapped, stripe, device.ordinal);
                mapped += stripe;
            }
        check_driver(cuMemSetAccess(base, bytes, access.data(), access.size()), "grant peer access");
    }
    catch (...)
    {
        release_stripes(base, mapped, stripes, size());
        (void)cuMemAddressFree(base, bytes);
        throw;
    }
    mapped_per_device += per_device;
    peak_mapped = std::max(peak_mapped, mapped_per_device);
    return reinterpret_cast<void*>(base);
}

void device_group::unmap(void* ptr, std::span<const std::size_t> stripes) noexcept
{
    // The primary stream joins every peer before releasing their storage.
    (void)cudaDeviceSynchronize();
    const auto base = reinterpret_cast<CUdeviceptr>(ptr);
    const auto per_device = std::accumulate(stripes.begin(), stripes.end(), std::size_t{});
    const auto bytes = per_device * size();
    release_stripes(base, bytes, stripes, size());
    (void)cuMemAddressFree(base, bytes);
    mapped_per_device -= per_device;
}

void device_group::report() const
{
    if (multiple())
        for (const auto& device : devices)
            std::clog << "CUDA device " << device.ordinal << " blocks " << device.blocks
                      << " mapped bytes " << peak_mapped << '\n';
}
} // namespace BioFVM
