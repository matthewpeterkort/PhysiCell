#pragma once

#include "simulation/cell/random.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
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

PC_HOST_DEVICE
static std::uint64_t cell_binomial(std::uint64_t trials, real probability, unsigned int seed,
                                   std::uint64_t step, gpu_cell_id cell, unsigned int purpose,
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
} // namespace BioFVM
