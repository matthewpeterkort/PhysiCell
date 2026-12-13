#pragma once

#include "../error.cuh"

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
        cudaEvent_t ready{};
        bool enabled_peer = false;
        std::uint64_t blocks = 0;
    };

    std::vector<participant> devices;
    std::size_t page_bytes = 0;
    std::size_t mapped_per_device = 0;
    std::size_t peak_mapped = 0;
    void initialize(unsigned int count);
    void release() noexcept;
    void drain() noexcept;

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
    std::vector<CUmemAccessDesc> memory_access() const;
    std::size_t free_bytes(unsigned int rank) const;
    std::size_t stripe_size(std::size_t bytes) const;
    void* map(std::span<const std::size_t> stripes);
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
        if (count == 1)
        {
            launch(0u, blocks);
            CUDA_CHECK(cudaGetLastError());
            if (multiple())
                devices.front().blocks += blocks;
            return;
        }
        const auto first = [=](unsigned int rank) {
            return static_cast<unsigned int>(static_cast<std::uint64_t>(blocks) * rank / count);
        };
        // Event generations are captured when the wait is enqueued. No host
        // synchronization is needed to use the same events at the next phase.
        const auto& root = devices.front();
        CUDA_CHECK(cudaEventRecord(root.ready));
        try
        {
            for (unsigned int rank = count; rank-- > 0;)
            {
                auto& device = devices[rank];
                CUDA_CHECK(cudaSetDevice(device.ordinal));
                if (rank)
                    CUDA_CHECK(cudaStreamWaitEvent(nullptr, root.ready, 0));
                const auto begin = first(rank);
                const auto length = first(rank + 1) - begin;
                launch(begin, length);
                CUDA_CHECK(cudaGetLastError());
                device.blocks += length;
                if (rank)
                    CUDA_CHECK(cudaEventRecord(device.ready));
            }
            for (unsigned int rank = 1; rank < count; ++rank)
                CUDA_CHECK(cudaStreamWaitEvent(nullptr, devices[rank].ready, 0));
        }
        catch (...)
        {
            drain();
            throw;
        }
    }
};
} // namespace BioFVM
