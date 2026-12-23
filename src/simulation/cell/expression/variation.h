#pragma once

#include "simulation/primitives/stochastic/random_bits.h"
#include "simulation/cell/expression/parameters.h"
#include "simulation/precision.h"

#include <cmath>
#include <cstdint>

namespace BioFVM
{
PC_HOST_DEVICE inline double variation_uniform(unsigned int seed, std::uint64_t birth,
                                               unsigned int sister, std::uint64_t key,
                                               std::uint64_t draw)
{
    const auto counter = mix_random_bits(mix_random_bits(key ^ 0x9e3779b97f4a7c15ULL) ^
                                         mix_random_bits(draw ^ 0x632be59bd9b4e019ULL));
    const auto bits = cell_random_bits(seed, counter, birth, 74, sister);
    return (double(bits >> 12) + 0.5) * 0x1.0p-52;
}

PC_HOST_DEVICE inline double variation_normal(unsigned int seed, std::uint64_t birth, unsigned int sister,
                                              std::uint64_t key)
{
    constexpr double two_pi = 6.283185307179586476925286766559;
    const auto u1 = variation_uniform(seed, birth, sister, key, 0);
    const auto u2 = variation_uniform(seed, birth, sister, key, 1);
    return sqrt(-2.0 * log(u1)) * cos(two_pi * u2);
}

struct production_activity_state
{
    double remaining_min{};
    double total_active_min{};
    double interval_fraction{};
    std::uint64_t switch_index{}, birth{};
    unsigned int sister{};
    unsigned int seed{};
    bool active{}, initialized{};

    PC_HOST_DEVICE double wait(unsigned int seed, const production_variation_parameters& p)
    {
        const auto index = switch_index++;
        const auto rate = active ? p.off_rate : p.on_rate;
        return rate > 0 ? -log(variation_uniform(seed, birth, sister, p.target_key, index)) / rate : 0;
    }

    PC_HOST_DEVICE void start(const production_variation_parameters& p, unsigned int seed,
                              std::uint64_t birth, unsigned int sister, bool daughter,
                              bool inherited_active)
    {
        this->birth = birth;
        this->sister = sister;
        this->seed = seed;
        initialized = true;
        switch_index = 0;
        total_active_min = 0;
        interval_fraction = 0;
        if (!p.activity)
        {
            active = false;
            remaining_min = 0;
            return;
        }
        if (daughter && p.daughter == production_daughter_state::inherit)
            active = inherited_active;
        else if (daughter || p.initial == production_initial_state::stationary)
            active = variation_uniform(seed, birth, sister, p.target_key ^ 0x9e3779b97f4a7c15ULL, 0) <
                     p.on_rate / (p.on_rate + p.off_rate);
        else
            active = p.initial == production_initial_state::on;
        remaining_min = wait(seed, p);
    }

    PC_HOST_DEVICE real advance(const production_variation_parameters& p, real dt)
    {
        double left = dt;
        double active_time = 0;
        const auto first_switch = switch_index;
        while (left > 0)
        {
            if ((active ? p.off_rate : p.on_rate) == 0)
            {
                if (active) active_time += left;
                break;
            }
            if (!(remaining_min > 0) || !std::isfinite(remaining_min))
                return real(-1);
            if (remaining_min > left)
            {
                if (active) active_time += left;
                remaining_min -= left;
                break;
            }
            if (active) active_time += remaining_min;
            // Refuse unresolved switching rather than silently truncating the dwell history.
            if (left - remaining_min == left || switch_index - first_switch >= 1'000'000)
                return real(-1);
            left -= remaining_min;
            active = !active;
            remaining_min = wait(seed, p);
        }
        total_active_min += active_time;
        interval_fraction = dt > 0 ? real(active_time / dt) : real(0);
        return std::isfinite(total_active_min) && total_active_min <= largest_real &&
               std::isfinite(interval_fraction) ? real(active_time) : real(-1);
    }
};

struct expression_capacity_state
{
    double z{};
    real multiplier = 1;

    PC_HOST_DEVICE bool update(const production_variation_parameters& p)
    {
        const double value = exp(p.log_sigma * z - 0.5 * p.log_sigma * p.log_sigma);
        if (!std::isfinite(value) || value > largest_real)
            return false;
        multiplier = real(value);
        return std::isfinite(multiplier);
    }

    PC_HOST_DEVICE bool start(const production_variation_parameters& p, unsigned int seed,
                              std::uint64_t birth, unsigned int sister, bool has_mother, double mother_z)
    {
        if (!p.capacity)
        {
            z = 0;
            multiplier = 1;
            return true;
        }
        if (!has_mother)
            z = variation_normal(seed, birth, sister, p.capacity_key);
        else
        {
            const double innovation = p.rho == 1 || p.rho == -1 ? 0 :
                sqrt(1.0 - p.rho * p.rho) * variation_normal(seed, birth, sister, p.capacity_key);
            z = p.rho * mother_z + innovation;
        }
        return update(p);
    }
};

struct production_variation_state
{
    production_activity_state activity;
    expression_capacity_state capacity;
    double requested_fmol{};
    bool initialized{};

    PC_HOST_DEVICE bool start(const production_variation_parameters& p, unsigned int seed,
                              std::uint64_t birth, unsigned int sister, bool daughter,
                              bool inherited_active, bool has_mother, double mother_z)
    {
        requested_fmol = 0;
        activity.start(p, seed, birth, sister, daughter, inherited_active);
        initialized = capacity.start(p, seed, birth, sister, has_mother, mother_z);
        return initialized;
    }
};
}
