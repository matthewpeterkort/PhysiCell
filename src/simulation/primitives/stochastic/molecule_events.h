#pragma once

#include "simulation/primitives/stochastic/binomial.h"
#include "simulation/primitives/quantities/molecules.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace BioFVM::primitives
{
struct molecule_events
{
    static constexpr std::uint64_t maximum_molecules = maximum_counted_molecules;
    static constexpr std::uint64_t maximum_request = 1u << 24;
    static constexpr unsigned int production_purpose = 61;
    static constexpr unsigned int degradation_purpose = 62;
    static constexpr unsigned int competition_purpose = 64;

    PC_HOST_DEVICE static bool molecules(real amount, std::uint64_t& result)
    {
        if (!std::isfinite(amount) || amount < 0)
            return false;
        const double value = static_cast<double>(amount) * molecules_per_fmol;
        const double rounded = ::floor(value + 0.5);
        if (!std::isfinite(value) || rounded > static_cast<double>(maximum_molecules) ||
            ::fabs(value - rounded) > 0.125)
            return false;
        result = static_cast<std::uint64_t>(rounded);
        return true;
    }

    PC_HOST_DEVICE static bool amount(std::uint64_t molecules, real& result)
    {
        if (molecules > maximum_molecules)
            return false;
        result = real(static_cast<double>(molecules) / molecules_per_fmol);
        return std::isfinite(result);
    }

    PC_HOST_DEVICE static bool floor_grant(real amount_fmol, std::uint64_t requested,
                                           std::uint64_t& granted)
    {
        if (!std::isfinite(amount_fmol) || amount_fmol < 0)
            return false;
        double value = static_cast<double>(amount_fmol) * molecules_per_fmol;
        if (!std::isfinite(value))
            return false;
        const double nearest = ::floor(value + 0.5);
        if (::fabs(value - nearest) <= std::numeric_limits<real>::epsilon() * value)
            value = nearest;
        const double whole = ::floor(value);
        if (whole < 0)
            return false;
        granted = static_cast<std::uint64_t>(whole > static_cast<double>(requested) ? requested : whole);
        return true;
    }

    PC_HOST_DEVICE static double uniform(unsigned int seed, std::uint64_t event, std::uint64_t cell,
                                         unsigned int purpose, unsigned int key, std::uint32_t draw)
    {
        const auto counter = mix_random_bits((static_cast<std::uint64_t>(key) << 32) | draw);
        const auto bits = cell_random_bits(seed, event ^ counter, cell, purpose, key);
        return (static_cast<double>(bits >> 12) + 0.5) * 0x1.0p-52;
    }

    PC_HOST_DEVICE static bool poisson(double mean, unsigned int seed, std::uint64_t event, std::uint64_t cell,
                                       unsigned int purpose, unsigned int key, std::uint64_t& result)
    {
        if (!std::isfinite(mean) || mean < 0 || mean > static_cast<double>(maximum_molecules))
            return false;
        if (mean == 0)
        {
            result = 0;
            return true;
        }
        if (mean < 30)
        {
            const double threshold = ::exp(-mean);
            double product = 1;
            std::uint32_t draw = 0;
            do
            {
                if (draw == std::numeric_limits<std::uint32_t>::max())
                    return false;
                product *= uniform(seed, event, cell, purpose, key, draw++);
            } while (product > threshold);
            result = draw - 1;
            return result <= maximum_request;
        }

        // Hoermann transformed rejection (PTRS) for larger Poisson means.
        const double root = ::sqrt(mean);
        const double b = 0.931 + 2.53 * root;
        const double a = -0.059 + 0.02483 * b;
        const double inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
        const double quick = 0.9277 - 3.6224 / (b - 2.0);
        for (std::uint32_t attempt = 0; attempt < 4096; ++attempt)
        {
            const double u = uniform(seed, event, cell, purpose, key, 2 * attempt) - 0.5;
            const double v = uniform(seed, event, cell, purpose, key, 2 * attempt + 1);
            const double us = 0.5 - ::fabs(u);
            if (us <= 0)
                continue;
            const double candidate = ::floor((2 * a / us + b) * u + mean + 0.43);
            if (candidate < 0 ||
                (us < 0.013 && v > us))
                continue;
            if (us >= 0.07 && v <= quick)
            {
                result = static_cast<std::uint64_t>(candidate);
                return result <= maximum_request;
            }
            const double accept = ::log(v * inverse_alpha / (a / (us * us) + b));
            const double mass = -mean + candidate * ::log(mean) - ::lgamma(candidate + 1);
            if (accept <= mass)
            {
                result = static_cast<std::uint64_t>(candidate);
                return result <= maximum_request;
            }
        }
        return false;
    }

    PC_HOST_DEVICE static bool production(real expected_fmol, unsigned int seed, std::uint64_t event,
                                          std::uint64_t cell, unsigned int key, std::uint64_t& requested,
                                          real& amount_fmol)
    {
        if (!std::isfinite(expected_fmol) || expected_fmol < 0 ||
            !poisson(static_cast<double>(expected_fmol) * molecules_per_fmol, seed, event, cell,
                     production_purpose, key, requested))
            return false;
        amount_fmol = real(double(requested) / molecules_per_fmol);
        return true;
    }

    PC_HOST_DEVICE static bool degradation(real opening_fmol, real integrated_hazard, unsigned int seed,
                                            std::uint64_t event, std::uint64_t cell, unsigned int key,
                                            std::uint64_t& requested, real& amount_fmol)
    {
        std::uint64_t opening{};
        if (!molecules(opening_fmol, opening) || !std::isfinite(integrated_hazard) || integrated_hazard < 0)
            return false;
        const auto probability = -expm1(-integrated_hazard);
        if (!std::isfinite(probability) || probability < 0 || probability > 1)
            return false;
        requested = cell_binomial(opening, probability, seed, event, cell, degradation_purpose, key);
        return amount(requested, amount_fmol);
    }
};
} // namespace BioFVM::primitives

namespace BioFVM
{
using primitives::molecule_events;
}
