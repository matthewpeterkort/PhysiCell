#include "gpu/multi_gpu/device_group.h"

namespace BioFVM
{
void initialize_backend() { Kokkos::initialize(); }
void check_device() {}

device_group::device_group(unsigned count)
{
    if (count != 1) throw std::runtime_error("Serial fixtures require exactly one device");
    initialize_execution();
    devices.push_back({0});
    devices.front().space.emplace();
}

void device_group::activate(const participant&) {}
void device_group::drain() noexcept {}
void device_group::release() noexcept {}
void device_group::fence_for_cleanup() noexcept {}
void device_group::report() const {}
size_t device_group::stripe_size(size_t) const { return 0; }
size_t device_group::free_bytes(unsigned) const { return 1ULL << 32; }
void* device_group::map(std::span<const size_t>) { throw std::runtime_error("No peer device"); }
void device_group::unmap(void*, std::span<const size_t>) noexcept {}
void device_group::grant_access(device_address, size_t) const {}
}
