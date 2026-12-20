#pragma once

#include "execution.h"

#if defined(KOKKOS_ENABLE_CUDA)
#include "gpu/cuda/sort.h"
#elif defined(KOKKOS_ENABLE_SYCL)
#include "gpu/sycl/sort.h"
#endif
