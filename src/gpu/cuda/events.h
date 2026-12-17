#pragma once

#include "gpu/cuda/error.h"

namespace BioFVM
{
// Kokkos fences wait on the host. These dependencies only order work on
// different execution instances, so the launch thread can keep submitting.
class phase_event
{
    cudaEvent_t event{};

public:
    phase_event() = default;
    phase_event(const phase_event&) = delete;
    phase_event& operator=(const phase_event&) = delete;
    ~phase_event()
    {
        if (event)
            (void)cudaEventDestroy(event);
    }

    void record(const ExecutionSpace& source)
    {
        if (!event)
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(event, source.cuda_stream()));
    }

    void wait(const ExecutionSpace& target) const
    {
        CUDA_CHECK(cudaStreamWaitEvent(target.cuda_stream(), event, 0));
    }
};
} // namespace BioFVM
