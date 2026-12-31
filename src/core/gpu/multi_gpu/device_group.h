#pragma once

#include "gpu/execution.h"
#if defined(KOKKOS_ENABLE_CUDA)
#include "gpu/cuda/events.h"
#include "gpu/cuda/virtual_memory.h"
#elif defined(KOKKOS_ENABLE_SYCL)
#include "gpu/sycl/events.h"
#include "gpu/sycl/virtual_memory.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace BioFVM
{
enum class device_scope { primary, all };

// One run owns a group. Device zero in the group is the caller's device.
// Dependent phases and ordered commits see one stream on that device.
class device_group
{
    struct participant
    {
        int ordinal;
        std::optional<ExecutionSpace> space;
        std::unique_ptr<phase_event> ready;
        bool enabled_peer = false;
        std::uint64_t blocks = 0;
    };

    std::vector<participant> devices;
    [[no_unique_address]] page_mappings mappings;
    std::size_t page_bytes = 0;
    std::size_t mapped_per_device = 0;
    std::size_t peak_mapped = 0;
    void initialize(unsigned int count);
    void release() noexcept;
    void drain() noexcept;
    static int primary_ordinal();
    static int visible_devices();
    static void require_access(int reader, int owner);
    static void activate(const participant& device);
    void connect(participant& device);
    void restore_primary() noexcept;

public:
    explicit device_group(unsigned int count);
    device_group(const device_group&) = delete;
    device_group& operator=(const device_group&) = delete;
    ~device_group() { release(); }

    unsigned int size() const noexcept { return static_cast<unsigned int>(devices.size()); }
    std::size_t page_size() const noexcept { return page_bytes; }
    bool multiple() const noexcept { return size() > 1; }
    void report() const;

    // Physical memory remains entirely on the selected GPUs. Small columns
    // use the primary device, accessible to its peers, to avoid page waste.
    int ordinal(unsigned int rank) const { return devices.at(rank).ordinal; }
    void grant_access(device_address base, std::size_t bytes) const;
    std::size_t free_bytes(unsigned int rank) const;
    std::size_t stripe_size(std::size_t bytes) const;
    void* map(std::span<const std::size_t> stripes);
    void fence_for_cleanup() noexcept;
    void unmap(void* base, std::span<const std::size_t> stripes) noexcept;

    template<class Launch>
    void dispatch(unsigned int blocks, Launch launch)
    {
        dispatch(device_scope::all, blocks, launch);
    }

    template<class Launch>
    void dispatch(device_scope scope, unsigned int blocks, Launch launch)
    {
        if (!blocks)
            return;
        const auto count = scope == device_scope::primary ? 1u : std::min(size(), blocks);
        const auto& root = *devices.front().space;
        if (count == 1)
        {
            launch(root, 0u, blocks);
            if (multiple())
                devices.front().blocks += blocks;
            return;
        }
        const auto first = [=](unsigned int rank) {
            return static_cast<unsigned int>(static_cast<std::uint64_t>(blocks) * rank / count);
        };
        devices.front().ready->record(root);
        try
        {
            for (unsigned int rank = count; rank-- > 0;)
            {
                auto& device = devices[rank];
                activate(device);
                if (rank)
                    devices.front().ready->wait(*device.space);
                const auto begin = first(rank);
                const auto length = first(rank + 1) - begin;
                launch(*device.space, begin, length);
                device.blocks += length;
                if (rank)
                    device.ready->record(*device.space);
            }
            for (unsigned int rank = 1; rank < count; ++rank)
                devices[rank].ready->wait(root);
        }
        catch (...)
        {
            drain();
            throw;
        }
    }
};
} // namespace BioFVM
