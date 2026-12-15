#pragma once

#include "../field.h"

#include <cstddef>
#include <vector>

namespace BioFVM
{
// For a no-flux line, let a = dt D/dx² and b = 1 + dt decay per sweep. Normalize
// each eliminated equation by its row sum. Its forward value is a weighted
// average of the decayed input and the previous forward value. Backward
// substitution is a second weighted average. Equal inputs stay equal in FP32.
struct thomas_coefficients
{
    std::vector<real> scale;
    struct axis
    {
        std::vector<real> forward, backward;
    };
    axis x, y, z;
};

inline thomas_coefficients make_thomas_coefficients(const gpu_solver_params& params)
{
    thomas_coefficients result;
    // Store the smaller weight, negated if the second operand is the base.
    const auto weight = [](double a, double b) {
        return static_cast<real>(a <= b ? a / (a + b) : -b / (a + b));
    };
    const auto axis = [&](const auto& denominator, const auto& coefficient) {
        thomas_coefficients::axis data;
        if constexpr (sizeof(real) == 8)
        {
            data.forward.assign(denominator.begin(), denominator.end());
            data.backward.assign(coefficient.begin(), coefficient.end());
            return data;
        }
        data.forward.resize(denominator.size());
        data.backward.resize(coefficient.size());
        for (const auto s : params.diff_subs)
        {
            const double a = params.c1[s], b = 1.0 + params.axis_decay[s];
            double incoming = 0;
            for (std::size_t i = s; i < denominator.size(); i += params.ns)
            {
                data.forward[i] = weight(incoming, b);
                data.backward[i] = weight(a, b + incoming);
                incoming = a * ((b + incoming) / (a + b + incoming));
            }
        }
        return data;
    };
    result.scale.assign(params.c1.begin(), params.c1.end());
    if constexpr (sizeof(real) == 4)
        for (const auto s : params.diff_subs)
            result.scale[s] = weight(params.axis_decay.at(s), 1.0);
    result.x = axis(params.denom_x, params.cx);
    result.y = axis(params.denom_y, params.cy);
    result.z = axis(params.denom_z, params.cz);
    return result;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline real thomas_blend(real current, real adjacent, real weight)
{
    const auto delta = adjacent - current;
    return weight < 0 ? adjacent + weight * delta : current + weight * delta;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline real thomas_forward(real value, real previous, real scale, real coefficient)
{
    if constexpr (sizeof(real) == 4)
        return thomas_blend(thomas_blend(value, 0, scale), previous, coefficient);
    return (value + scale * previous) / coefficient;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline real thomas_backward(real value, real previous, real coefficient)
{
    if constexpr (sizeof(real) == 4)
        return thomas_blend(value, previous, coefficient);
    return value - coefficient * previous;
}
} // namespace BioFVM
