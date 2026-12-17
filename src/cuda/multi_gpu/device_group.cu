#include "cuda/execution.cuh"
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
#ifdef KOKKOS_ENABLE_SYCL
    auto source = device_queue(reader).get_device();
    const auto target = device_queue(owner).get_device();
    const bool access = source.ext_oneapi_can_access_peer(target);
    const bool native = source.ext_oneapi_can_access_peer(target, sycl::ext::oneapi::peer_access::atomics_supported);
#elif defined(KOKKOS_ENABLE_CUDA)
    int access = 0, native = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access, reader, owner));
    CUDA_CHECK(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, reader, owner));
#endif
    if (!access || !native)
        throw std::runtime_error("GPUs " + std::to_string(reader) + " and " + std::to_string(owner) +
            " need direct peer access and native peer atomics. Select a connected group.");
}
} // namespace

device_group::device_group(unsigned int count)
{
    if (!count)
        throw std::invalid_argument("CUDA device count must be positive");
    initialize_execution();
    int primary = 0;
#ifdef KOKKOS_ENABLE_SYCL
    const auto& q = execution().sycl_queue();
    const auto visible = q.get_context().get_devices();
    primary = std::find(visible.begin(), visible.end(), q.get_device()) - visible.begin();
    std::clog << "SYCL device " << primary << ": " << q.get_device().get_info<sycl::info::device::name>() << '\n';
#elif defined(KOKKOS_ENABLE_CUDA)
    primary = execution().cuda_device();
#endif
    devices.push_back({primary});
    if (count == 1)
        return;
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
    const auto primary = devices.front().ordinal;
    int visible = 1;
#ifdef KOKKOS_ENABLE_SYCL
    visible = execution().sycl_queue().get_context().get_devices().size();
#elif defined(KOKKOS_ENABLE_CUDA)
    CUDA_CHECK(cudaGetDeviceCount(&visible));
#endif
    if (count > static_cast<unsigned int>(visible))
        throw std::invalid_argument("Requested " + std::to_string(count) +
            " GPUs but only " + std::to_string(visible) + " are visible");
    devices.reserve(count);
    for (int ordinal = 0; size() < count; ++ordinal)
        if (ordinal != primary)
            devices.push_back({ordinal});

    page_bytes = 1;
    for (const auto& device : devices)
    {
        for (const auto& other : devices)
            if (device.ordinal != other.ordinal)
                require_access(device.ordinal, other.ordinal);
        const auto minimum = page_granularity(device.ordinal);
        if (!minimum)
            throw std::runtime_error("Multi-GPU storage requires virtual memory management");
        page_bytes = std::lcm(page_bytes, minimum);
    }

    for (auto& device : devices)
    {
        device.ready = std::make_unique<phase_event>();
        if (device.ordinal == primary)
            continue;
#ifdef KOKKOS_ENABLE_SYCL
        auto queue = device_queue(device.ordinal);
        queue.get_device().ext_oneapi_enable_peer_access(execution().sycl_queue().get_device());
        device.enabled_peer = true;
        device.space.emplace(queue);
#elif defined(KOKKOS_ENABLE_CUDA)
        CUDA_CHECK(cudaSetDevice(device.ordinal));
        const auto status = cudaDeviceEnablePeerAccess(primary, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            (void)cudaGetLastError();
        else
        {
            CUDA_CHECK(status);
            device.enabled_peer = true;
        }
        device.space.emplace(Kokkos::Cuda(cudaStream_t{}));
#endif
    }
    activate(devices.front());
}

void device_group::activate(participant& device)
{
#ifdef KOKKOS_ENABLE_CUDA
    CUDA_CHECK(cudaSetDevice(device.ordinal));
#endif
    peer_execution = device.space ? &*device.space : nullptr;
}

void device_group::drain() noexcept
{
    try
    {
        for (auto it = devices.rbegin(); it != devices.rend(); ++it)
        {
            activate(*it);
            execution().fence();
        }
    }
    catch (...) {}
    peer_execution = nullptr;
#ifdef KOKKOS_ENABLE_CUDA
    (void)cudaSetDevice(devices.front().ordinal);
#endif
}

void device_group::release() noexcept
{
    if (!multiple())
        return;
    drain();
    for (auto& device : devices)
    {
#ifdef KOKKOS_ENABLE_CUDA
        (void)cudaSetDevice(device.ordinal);
        device.ready.reset();
        device.space.reset();
        if (device.enabled_peer)
            (void)cudaDeviceDisablePeerAccess(devices.front().ordinal);
#elif defined(KOKKOS_ENABLE_SYCL)
        if (device.enabled_peer)
            device_queue(device.ordinal).get_device().ext_oneapi_disable_peer_access(execution().sycl_queue().get_device());
#endif
    }
#ifdef KOKKOS_ENABLE_CUDA
    (void)cudaSetDevice(devices.front().ordinal);
#endif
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
#ifdef KOKKOS_ENABLE_SYCL
    const auto device = device_queue(devices.at(rank).ordinal).get_device();
    if (device.has(sycl::aspect::ext_intel_free_memory))
        return device.get_info<sycl::ext::intel::info::device::free_memory>();
    return device.get_info<sycl::info::device::global_mem_size>();
#elif defined(KOKKOS_ENABLE_CUDA)
    if (rank)
        CUDA_CHECK(cudaSetDevice(devices.at(rank).ordinal));
    std::size_t available = 0, total = 0;
    const auto result = cudaMemGetInfo(&available, &total);
    if (rank)
        CUDA_CHECK(cudaSetDevice(devices.front().ordinal));
    CUDA_CHECK(result);
    return available;
#endif
}

std::vector<page_access> device_group::memory_access() const
{
    std::vector<page_access> access;
    for (const auto& device : devices)
#ifndef KOKKOS_ENABLE_CUDA
        access.push_back({{device.ordinal}});
#else
        access.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, device.ordinal}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
#endif
    return access;
}

namespace
{
void release_stripes(device_address base, std::size_t mapped, std::span<const std::size_t> stripes,
                     unsigned int devices) noexcept
{
    std::size_t offset = 0;
    for (const auto stripe : stripes)
        for (unsigned int i = 0; i < devices && offset < mapped; ++i)
        {
            discard_pages(base + offset, stripe);
            offset += stripe;
        }
}
}

void* device_group::map(std::span<const std::size_t> stripes)
{
    const auto per_device = std::accumulate(stripes.begin(), stripes.end(), std::size_t{});
    const auto bytes = per_device * size();
    device_address base = 0;
    reserve_pages(base, bytes);
    std::size_t mapped = 0;
    try
    {
        for (const auto stripe : stripes)
            for (const auto& device : devices)
            {
                map_device_pages(base + mapped, stripe, device.ordinal);
                mapped += stripe;
            }
#ifdef KOKKOS_ENABLE_CUDA
        const auto access = memory_access();
        check_driver(cuMemSetAccess(base, bytes, access.data(), access.size()), "grant peer access");
#endif
    }
    catch (...)
    {
        release_stripes(base, mapped, stripes, size());
        release_pages(base, bytes);
        throw;
    }
    mapped_per_device += per_device;
    peak_mapped = std::max(peak_mapped, mapped_per_device);
    return reinterpret_cast<void*>(base);
}

void device_group::unmap(void* ptr, std::span<const std::size_t> stripes) noexcept
{
    // The primary stream joins every peer before releasing their storage.
    execution().fence();
    const auto base = reinterpret_cast<device_address>(ptr);
    const auto per_device = std::accumulate(stripes.begin(), stripes.end(), std::size_t{});
    const auto bytes = per_device * size();
    release_stripes(base, bytes, stripes, size());
    release_pages(base, bytes);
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
