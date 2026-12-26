#include "gpu/context.h"
#include "gpu/multi_gpu/device_group.h"
#include "gpu/multi_gpu/cleanup.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace BioFVM
{
static int selected_device()
{
    const auto* requested = std::getenv("PHYSICELL_SYCL_DEVICE");
    const std::string_view target = requested ? requested : "gpu";
    if (target != "gpu" && target != "cpu")
        throw std::invalid_argument("PHYSICELL_SYCL_DEVICE must be gpu or cpu");
    const auto devices = sycl::device::get_devices();
    const auto selected = std::find_if(devices.begin(), devices.end(), [target](const sycl::device& d) {
        return target == "cpu" ? d.is_cpu() :
            d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            d.get_info<sycl::info::device::vendor_id>() == 0x8086;
    });
    if (selected == devices.end())
        throw std::runtime_error("No matching SYCL device. Check sycl-ls and ONEAPI_DEVICE_SELECTOR");
    if (!selected->has(sycl::aspect::fp64) || !selected->has(sycl::aspect::atomic64) ||
        !selected->has(sycl::aspect::usm_device_allocations) || !selected->has(sycl::aspect::usm_host_allocations))
        throw std::runtime_error("SYCL requires FP64, atomic64, and device and host USM");
    return static_cast<int>(selected - devices.begin());
}

void check_device() { (void)selected_device(); }

void initialize_backend()
{
    Kokkos::InitializationSettings settings;
    settings.set_device_id(selected_device());
    Kokkos::initialize(settings);
}

int device_group::primary_ordinal()
{
    const auto queue = ExecutionSpace{}.sycl_queue();
    const auto visible = queue.get_context().get_devices();
    const auto primary = std::find(visible.begin(), visible.end(), queue.get_device()) - visible.begin();
    std::clog << "SYCL device " << primary << ": " << queue.get_device().get_info<sycl::info::device::name>() << '\n';
    return static_cast<int>(primary);
}

int device_group::visible_devices()
{
    return static_cast<int>(ExecutionSpace{}.sycl_queue().get_context().get_devices().size());
}

void device_group::require_access(int reader, int owner)
{
    auto source = device_queue(reader).get_device();
    const auto target = device_queue(owner).get_device();
    if (!source.ext_oneapi_can_access_peer(target) ||
        !source.ext_oneapi_can_access_peer(target, sycl::ext::oneapi::peer_access::atomics_supported))
        throw std::runtime_error("GPUs " + std::to_string(reader) + " and " + std::to_string(owner) +
            " need direct peer access and native peer atomics. Select a connected group.");
}

void device_group::connect(participant& device)
{
    auto queue = device_queue(device.ordinal);
    queue.get_device().ext_oneapi_enable_peer_access(devices.front().space->sycl_queue().get_device());
    device.enabled_peer = true;
    device.space.emplace(queue);
}

// SYCL selects a device through its queue and grants access when mapping pages.
void device_group::activate(const participant&) {}
void device_group::restore_primary() noexcept {}
void device_group::grant_access(device_address, std::size_t) const {}

void device_group::release() noexcept
{
    if (!multiple())
        return;
    drain();
    cleanup_devices(devices, [this](const participant& device) {
        if (device.enabled_peer)
            device_queue(device.ordinal).get_device().ext_oneapi_disable_peer_access(
                devices.front().space->sycl_queue().get_device());
    });
}

std::size_t device_group::free_bytes(unsigned int rank) const
{
    const auto device = device_queue(devices.at(rank).ordinal).get_device();
    if (device.has(sycl::aspect::ext_intel_free_memory))
        return device.get_info<sycl::ext::intel::info::device::free_memory>();
    return device.get_info<sycl::info::device::global_mem_size>();
}

} // namespace BioFVM
