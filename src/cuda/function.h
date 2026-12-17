#pragma once

// Numerical headers are also used by the standalone host reference tests.
#ifdef PHYSICELL_KOKKOS
#include <Kokkos_Macros.hpp>
#define PC_FUNCTION KOKKOS_FUNCTION
#else
#define PC_FUNCTION
#endif
