#pragma once

#include "../cell.h"
#include "../device_buffer.cuh"
#include "../precision.h"

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct volume_components
{
    real nuclear, fluid, nuclear_solid, cytoplasmic_solid;
};

static_assert(sizeof(volume_components) == 4 * sizeof(real));

// In a staged launch, first_host is the initial slot in the current batch.
struct volume_column
{
    volume_components* device{};
    volume_components* tail{};
    cell_slot first_host{};

    __device__ volume_components& operator[](cell_slot slot) const
    {
        return slot < first_host ? device[slot] : tail[slot - first_host];
    }
};

// Three streams allow a read, a phenotype update and a write to overlap.
// Each device creates its own queues only when its host-backed rows are live.
struct volume_batch
{
    cudaStream_t stream{};
    cudaEvent_t finished{};
    device_buffer<volume_components> contents;

    volume_batch() = default;
    volume_batch(const volume_batch&) = delete;
    volume_batch& operator=(const volume_batch&) = delete;

    void prepare(std::size_t count)
    {
        contents.reserve(count);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));
    }

    ~volume_batch()
    {
        if (stream)
        {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
        if (finished)
            (void)cudaEventDestroy(finished);
    }
};

struct volume_pipeline
{
    static constexpr unsigned int batch_size = 262'144;
    int ordinal;
    std::array<volume_batch, 3> batches;
    cudaEvent_t ready{};

    explicit volume_pipeline(int device) : ordinal(device)
    {
        for (auto& batch : batches)
            batch.prepare(batch_size);
        CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }

    ~volume_pipeline() { (void)cudaEventDestroy(ready); }
};

class host_volumes
{
    volume_components* base = nullptr;
    std::vector<std::unique_ptr<volume_pipeline>> pipelines;

public:
    host_volumes() = default;
    host_volumes(const host_volumes&) = delete;
    host_volumes& operator=(const host_volumes&) = delete;

    ~host_volumes()
    {
        if (!base)
            return;
        // The primary stream joins all peer and copy streams. Drain them
        // before releasing any CPU pages still visible to device code.
        int primary = 0;
        (void)cudaGetDevice(&primary);
        (void)cudaDeviceSynchronize();
        for (auto& pipeline : pipelines)
        {
            (void)cudaSetDevice(pipeline->ordinal);
            pipeline.reset();
        }
        (void)cudaSetDevice(primary);
        (void)cudaFreeHost(base);
    }

    volume_components* allocate(cell_slot slots)
    {
        if (!slots)
            return nullptr;
        if (slots > std::numeric_limits<std::size_t>::max() / sizeof(volume_components))
            throw std::length_error("Host volume storage exceeds size_t");
        const auto bytes = static_cast<std::size_t>(slots) * sizeof(volume_components);
        CUDA_CHECK(cudaHostAlloc(&base, bytes,
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        volume_components* alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&alias, base, 0));
        if (alias != base)
            throw std::runtime_error("Host volume storage requires unified virtual addressing");
        return base;
    }

    volume_pipeline& local_pipeline()
    {
        int current;
        CUDA_CHECK(cudaGetDevice(&current));
        for (auto& pipeline : pipelines)
            if (pipeline->ordinal == current)
                return *pipeline;
        return *pipelines.emplace_back(std::make_unique<volume_pipeline>(current));
    }
};
} // namespace BioFVM
