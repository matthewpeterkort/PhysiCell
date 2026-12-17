#pragma once

#include "cuda/execution.cuh"

#include <stdexcept>
#include <string>

#ifdef KOKKOS_ENABLE_CUDA
namespace BioFVM
{
inline void check_cuda(cudaError_t status, const char* operation, const char* file, int line)
{
    if (status == cudaSuccess)
        return;
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("[BioFVM-CUDA] ") + operation + " failed at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(status));
}

#define CUDA_CHECK(call)                                                       \
    check_cuda((call), #call, __FILE__, __LINE__)
} // namespace BioFVM
#endif
