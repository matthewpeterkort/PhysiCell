#pragma once

#include <limits>
#include <type_traits>

namespace BioFVM {

#if PHYSICELL_FP32
using real = float;
#else
using real = double;
#endif

using real_bits = std::conditional_t<sizeof(real) == 4, unsigned int, unsigned long long>;
static_assert(sizeof(real_bits) == sizeof(real));
inline constexpr real largest_real = std::numeric_limits<real>::max();
inline constexpr real search_margin = sizeof(real) == 4 ? real(8) * std::numeric_limits<real>::epsilon() : real(1e-12);
static_assert(std::numeric_limits<real>::is_iec559);
static_assert(sizeof(real) == 4 || sizeof(real) == 8);

} // namespace BioFVM
