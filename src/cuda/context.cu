#include "context.h"
#include "error.cuh"

namespace BioFVM {
void prepare_standalone_context()
{
    // Let the launch thread sleep while a population or snapshot read waits.
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
}

void gpu_finish_pending_work()
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

void gpu_release_standalone_context()
{
    CUDA_CHECK(cudaDeviceReset());
}
} // namespace BioFVM
