#include "gpu/context.h"
#include "gpu/multi_gpu/device_group.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace BioFVM
{
void initialize_backend() { Kokkos::initialize(); }

int device_group::primary_ordinal() { return ExecutionSpace{}.cuda_device(); }

static int device_count()
{
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

void check_device()
{
    if (device_count() == 0)
        throw std::runtime_error("No CUDA device is visible");
}

int device_group::visible_devices() { return device_count(); }

void device_group::require_access(int reader, int owner)
{
    int access = 0, native = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access, reader, owner));
    CUDA_CHECK(cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported, reader, owner));
    if (!access || !native)
        throw std::runtime_error("GPUs " + std::to_string(reader) + " and " + std::to_string(owner) +
            " need direct peer access and native peer atomics. Select a connected group.");
}

void device_group::activate(const participant& device) { CUDA_CHECK(cudaSetDevice(device.ordinal)); }

void device_group::connect(participant& device)
{
    activate(device);
    const auto status = cudaDeviceEnablePeerAccess(devices.front().ordinal, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled)
        (void)cudaGetLastError();
    else
    {
        CUDA_CHECK(status);
        device.enabled_peer = true;
    }
    device.space.emplace(cudaStream_t{});
}

void device_group::restore_primary() noexcept { (void)cudaSetDevice(devices.front().ordinal); }

void device_group::release() noexcept
{
    if (!multiple())
        return;
    drain();
    for (auto& device : devices)
    {
        (void)cudaSetDevice(device.ordinal);
        device.ready.reset();
        device.space.reset();
        if (device.enabled_peer)
            (void)cudaDeviceDisablePeerAccess(devices.front().ordinal);
    }
    restore_primary();
}

void device_group::grant_access(device_address base, std::size_t bytes) const
{
    std::vector<CUmemAccessDesc> access;
    access.reserve(devices.size());
    for (const auto& device : devices)
        access.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, device.ordinal}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    check_driver(cuMemSetAccess(base, bytes, access.data(), access.size()), "grant device page access");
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

} // namespace BioFVM
