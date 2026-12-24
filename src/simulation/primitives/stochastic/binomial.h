#pragma once

#include "simulation/primitives/stochastic/random_bits.h"
#include "simulation/precision.h"

#include <cmath>
#include <cstdint>

namespace BioFVM::primitives
{
PC_HOST_DEVICE
static double binomial_left_ratio(std::uint64_t k, double n, double p, double q)
{
    return static_cast<double>(k) * q / ((n - static_cast<double>(k) + 1.0) * p);
}

PC_HOST_DEVICE
static double binomial_right_ratio(std::uint64_t k, double n, double p, double q)
{
    return (n - static_cast<double>(k)) * p / ((static_cast<double>(k) + 1.0) * q);
}

// Stirling's log-factorial remainder. At k >= 32 the omitted term is below 3e-17.
PC_HOST_DEVICE static double binomial_log_correction(double k)
{
    const double inverse = 1.0 / k;
    const double z = inverse * inverse;
    return inverse * (1.0 / 12.0 - z * (1.0 / 360.0 - z * (1.0 / 1260.0 - z / 1680.0)));
}

// Sum of mode-relative weights = 1 / Pr(X = mode). The two log arguments
// use equal and opposite residuals to avoid cancellation for large n.
PC_HOST_DEVICE static double binomial_normalizer(double k, double n, double p)
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    const double other = n - k;
    const double delta = n * p - k;
    const double tilt = k * ::log1p(delta / k) + other * ::log1p(-delta / other);
    return ::sqrt(two_pi * k * (other / n)) *
        ::exp(binomial_log_correction(k) + binomial_log_correction(other) - binomial_log_correction(n) - tilt);
}

PC_HOST_DEVICE
inline std::uint64_t cell_binomial(std::uint64_t trials, real probability, unsigned int seed,
                                   std::uint64_t step, std::uint64_t cell, unsigned int purpose,
                                   unsigned int draw_key)
{
    if (trials == 0 || probability <= 0)
        return 0;
    if (probability >= 1)
        return trials;

    const bool complement = probability > real(0.5);
    const double p = complement ? 1.0 - static_cast<double>(probability) : static_cast<double>(probability);
    const double q = 1.0 - p;
    const double n = static_cast<double>(trials);
    const auto mode = static_cast<std::uint64_t>(::floor((n + 1.0) * p));
    const auto bits = cell_random_bits(seed, step, cell, purpose, draw_key);
    const double draw = static_cast<double>(bits >> 11) * 0x1.0p-53;

    if (mode >= 32 && trials - mode >= 32 && trials <= 1'000'000)
    {
        const double sum = binomial_normalizer(static_cast<double>(mode), n, p);
        const double target = draw * sum;
        // Use the original summation at a probability boundary. Preserve
        // its mode, left, right draw order and its seeded trajectories.
        const double guard = 1e-10 * sum;
        double left = 1.0, right = 1.0, cumulative = 1.0;
        if (target + guard < cumulative) return complement ? trials - mode : mode;
        for (std::uint64_t i = 1; i <= mode && i <= trials - mode && target > cumulative + guard; ++i)
        {
            left *= binomial_left_ratio(mode - i + 1, n, p, q);
            cumulative += left;
            if (target + guard < cumulative) return complement ? trials - (mode - i) : mode - i;
            if (target <= cumulative + guard) break;
            right *= binomial_right_ratio(mode + i - 1, n, p, q);
            cumulative += right;
            if (target + guard < cumulative) return complement ? trials - (mode + i) : mode + i;
        }
    }

    constexpr double tail_tolerance = 1e-18;
    double total = 1.0;
    std::uint64_t left_k = mode, right_k = mode;
    double left_weight = 1.0, right_weight = 1.0;
    bool left_active = left_k > 0;
    bool right_active = right_k < trials;
    while (left_active || right_active)
    {
        if (left_active)
        {
            left_weight *= binomial_left_ratio(left_k, n, p, q);
            --left_k;
            total += left_weight;
            const double next = left_k ? binomial_left_ratio(left_k, n, p, q) : 0.0;
            left_active = left_k && left_weight > tail_tolerance * total * (1.0 - next);
        }
        if (right_active)
        {
            right_weight *= binomial_right_ratio(right_k, n, p, q);
            ++right_k;
            total += right_weight;
            const double next = right_k < trials ? binomial_right_ratio(right_k, n, p, q) : 0.0;
            right_active = right_k < trials && right_weight > tail_tolerance * total * (1.0 - next);
        }
    }

    const double target = draw * total;
    double cumulative = 1.0;
    if (target < cumulative)
        return complement ? trials - mode : mode;
    left_k = right_k = mode;
    left_weight = right_weight = 1.0;
    left_active = left_k > 0;
    right_active = right_k < trials;
    while (left_active || right_active)
    {
        if (left_active)
        {
            left_weight *= binomial_left_ratio(left_k, n, p, q);
            --left_k;
            cumulative += left_weight;
            if (target < cumulative)
                return complement ? trials - left_k : left_k;
            const double next = left_k ? binomial_left_ratio(left_k, n, p, q) : 0.0;
            left_active = left_k && left_weight > tail_tolerance * total * (1.0 - next);
        }
        if (right_active)
        {
            right_weight *= binomial_right_ratio(right_k, n, p, q);
            ++right_k;
            cumulative += right_weight;
            if (target < cumulative)
                return complement ? trials - right_k : right_k;
            const double next = right_k < trials ? binomial_right_ratio(right_k, n, p, q) : 0.0;
            right_active = right_k < trials && right_weight > tail_tolerance * total * (1.0 - next);
        }
    }
    return complement ? trials - mode : mode;
}
} // namespace BioFVM::primitives

namespace BioFVM
{
using primitives::cell_binomial;
}
