#include "cuda/execution.cuh"
// The CUDA population is private to this translation unit. Field transfers
// and diffusion are linked separately and shared with the component tests.
#include "population/setup.cuh"
#include "population/observation.cuh"
#include "population/snapshot.cuh"
#include "population/timestep.cuh"
#include "population/checkpoint.cuh"
