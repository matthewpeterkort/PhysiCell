#pragma once

#include "error.cuh"

namespace BioFVM
{
// Kokkos fences wait on the host. These dependencies only order work on
// different execution instances, so the launch thread can keep submitting.
class phase_event
{
#ifdef KOKKOS_ENABLE_CUDA
    cudaEvent_t event{};
#elif defined(KOKKOS_ENABLE_SYCL)
    sycl::event event;
#endif

public:
    phase_event() = default;
    phase_event(const phase_event&) = delete;
    phase_event& operator=(const phase_event&) = delete;
    ~phase_event()
    {
#ifdef KOKKOS_ENABLE_CUDA
        if (event)
            (void)cudaEventDestroy(event);
#endif
    }

    void record(const ExecutionSpace& source)
    {
#ifdef KOKKOS_ENABLE_CUDA
        if (!event)
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(event, source.cuda_stream()));
#elif defined(KOKKOS_ENABLE_SYCL)
        event = source.sycl_queue().ext_oneapi_submit_barrier();
#endif
    }

    void wait(const ExecutionSpace& target) const
    {
#ifdef KOKKOS_ENABLE_CUDA
        CUDA_CHECK(cudaStreamWaitEvent(target.cuda_stream(), event, 0));
#elif defined(KOKKOS_ENABLE_SYCL)
        target.sycl_queue().ext_oneapi_submit_barrier({event});
#endif
    }
};
} // namespace BioFVM
