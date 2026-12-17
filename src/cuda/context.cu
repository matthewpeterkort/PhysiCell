#include "context.h"
#include "error.cuh"

namespace BioFVM {
void prepare_standalone_context()
{
    // Let the launch thread sleep while a population or snapshot read waits.
#ifdef PHYSICELL_SYCL
    (void)intel_gpu::queue();
#else
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
#endif
}

void gpu_finish_pending_work()
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

void gpu_release_standalone_context()
{
#ifdef PHYSICELL_SYCL
    gpu_finish_pending_work();
#else
    CUDA_CHECK(cudaDeviceReset());
#endif
}
} // namespace BioFVM
