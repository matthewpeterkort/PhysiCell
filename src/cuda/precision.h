#pragma once

#include <limits>

namespace BioFVM {

#if PHYSICELL_FP32
using real = float;
#else
using real = double;
#endif

static_assert(std::numeric_limits<real>::is_iec559);
static_assert(sizeof(real) == 4 || sizeof(real) == 8);

} // namespace BioFVM
