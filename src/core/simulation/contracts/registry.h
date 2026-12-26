#pragma once

#include <concepts>

namespace BioFVM
{
template<class... Types>
inline constexpr bool distinct_types = true;

template<class First, class... Rest>
inline constexpr bool distinct_types<First, Rest...> =
    (!std::same_as<First, Rest> && ...) && distinct_types<Rest...>;
}
