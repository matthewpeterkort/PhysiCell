#pragma once

#include "gpu/execution.h"

namespace BioFVM
{
// Kokkos fences wait on the host. These dependencies only order work on
// different execution instances, so the launch thread can keep submitting.
class phase_event
{
    sycl::event event;

public:
    phase_event() = default;
    phase_event(const phase_event&) = delete;
    phase_event& operator=(const phase_event&) = delete;

    void record(const ExecutionSpace& source)
    {
        event = source.sycl_queue().ext_oneapi_submit_barrier();
    }

    void wait(const ExecutionSpace& target) const
    {
        target.sycl_queue().ext_oneapi_submit_barrier({event});
    }
};
} // namespace BioFVM
