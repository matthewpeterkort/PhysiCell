// Included by the CUDA diffusion translation unit to share its field and math.
#if defined(__CUDACC__) && defined(BioFVM_USE_CUDA)

#include "detail/resident_types.cuh"
#include "detail/resident_operations.cuh"
#include "detail/resident_population.cuh"
#include "detail/resident_timestep.cuh"

#else
gpu_resident_cells* gpu_resident_cells_start(gpu_field*, const resident_population&, unsigned int) { return nullptr; }
void gpu_resident_cells_free(gpu_resident_cells*) {}
void gpu_resident_cells_step(gpu_resident_cells*, double, double, double) {}
unsigned int gpu_resident_cells_count(gpu_resident_cells*) { return 0; }
void gpu_resident_cells_snapshot(gpu_resident_cells*, resident_snapshot&) {}
#endif
