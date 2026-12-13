// The CUDA population is private to this translation unit. Field transfers
// and diffusion are linked separately and shared with the component tests.
#include "population/setup.cuh"
#include "population/observation.cuh"
#include "population/snapshot.cuh"
#include "population/timestep.cuh"
#include "population/checkpoint.cuh"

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
