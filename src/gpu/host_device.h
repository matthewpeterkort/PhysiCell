#pragma once

// GPU kernels call these helpers through Kokkos. Host model setup and
// reference tests compile the same headers without Kokkos.
#ifdef PHYSICELL_KOKKOS
#include <Kokkos_Macros.hpp>
#define PC_HOST_DEVICE KOKKOS_FUNCTION
#else
#define PC_HOST_DEVICE
#endif
