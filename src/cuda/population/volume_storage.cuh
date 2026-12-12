#pragma once

#include "../device_buffer.cuh"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
struct volume_components
{
    double nuclear, fluid, nuclear_solid, cytoplasmic_solid;
};

static_assert(sizeof(volume_components) == 32);

// An immutable table is indexed by type. Mutable columns use dense slots.
// In a staged launch, first_host is the initial slot in the current batch.
struct volume_column
{
    volume_components* device{};
    volume_components* tail{};
    unsigned int first_host{};
    const volume_components* shared{};

    __device__ volume_components& operator[](unsigned int slot) const
    {
        return slot < first_host ? device[slot] : tail[slot - first_host];
    }

    __device__ const volume_components& read(unsigned int slot, unsigned int type) const
    {
        return shared ? shared[type] : (*this)[slot];
    }

    __device__ void store(unsigned int slot, volume_components value) const
    {
        if (!shared)
            (*this)[slot] = value;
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

    void prepare(unsigned int count)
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

    volume_components* allocate(unsigned int slots)
    {
        if (!slots)
            return nullptr;
        CUDA_CHECK(cudaHostAlloc(&base, slots * sizeof(volume_components),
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
