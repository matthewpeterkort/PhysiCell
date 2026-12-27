#include "gpu/context.h"
#include "gpu/execution.h"
#include "device_group.h"
#include "cleanup.h"

#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace BioFVM
{
device_group::device_group(unsigned int count)
{
    if (!count)
        throw std::invalid_argument("GPU device count must be positive");
    initialize_execution();
    devices.push_back({primary_ordinal()});
    devices.front().space.emplace();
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
    const int visible = visible_devices();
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
        if (device.ordinal != primary)
            connect(device);
    }
    activate(devices.front());
}

void device_group::drain() noexcept
{
    cleanup_devices(devices, [](participant& device) {
        if (!device.space)
            return;
        activate(device);
        device.space->fence();
    });
    restore_primary();
}

std::size_t device_group::stripe_size(std::size_t bytes) const
{
    const auto unit = page_bytes * size();
    if (!multiple() || bytes < unit)
        return 0;
    if (bytes > std::numeric_limits<std::size_t>::max() - (unit - 1))
        throw std::length_error("Distributed GPU allocation is too large");
    return ((bytes + unit - 1) / unit) * page_bytes;
}

namespace
{
void release_stripes(page_mappings& mappings, device_address base, std::size_t mapped, std::span<const std::size_t> stripes,
                     unsigned int devices) noexcept
{
    std::size_t offset = 0;
    for (const auto stripe : stripes)
        for (unsigned int i = 0; i < devices && offset < mapped; ++i)
        {
            mappings.discard(base + offset, stripe);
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
                mappings.map(base + mapped, stripe, device.ordinal);
                mapped += stripe;
            }
        grant_access(base, bytes);
    }
    catch (...)
    {
        release_stripes(mappings, base, mapped, stripes, size());
        release_pages(base, bytes);
        throw;
    }
    mapped_per_device += per_device;
    peak_mapped = std::max(peak_mapped, mapped_per_device);
    return reinterpret_cast<void*>(base);
}

void device_group::fence_for_cleanup() noexcept
{
    // The primary stream joins every peer before releasing their storage.
    auto& primary = devices.front();
    cleanup_device(primary.ordinal, [&] { primary.space->fence(); });
}

void device_group::unmap(void* ptr, std::span<const std::size_t> stripes) noexcept
{
    fence_for_cleanup();
    const auto base = reinterpret_cast<device_address>(ptr);
    const auto per_device = std::accumulate(stripes.begin(), stripes.end(), std::size_t{});
    const auto bytes = per_device * size();
    release_stripes(mappings, base, bytes, stripes, size());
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
