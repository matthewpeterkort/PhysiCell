#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
// Below this size, use the existing primary-device sort and placement.
inline constexpr unsigned int minimum_rows_per_device = 1u << 20;

// Each band runs once across the GPUs in rank order. Give the occupied
// rows and spare rows their own bands without increasing the reservation.
inline std::vector<std::size_t> memory_stripes(std::size_t whole, std::size_t occupied)
{
    if (!whole)
        return {};
    if (!occupied || occupied >= whole)
        return {whole};
    return {occupied, whole - occupied};
}

struct stripe_range
{
    std::size_t rank;
    std::size_t bytes;
};

inline stripe_range locate_stripe(std::span<const std::size_t> stripes, std::size_t devices,
                                  std::size_t offset, std::size_t end)
{
    if (offset >= end)
        throw std::out_of_range("Empty GPU stripe range");
    const auto remaining = end - offset;
    for (const auto width : stripes)
    {
        const auto rank = offset / width;
        if (rank < devices)
            return {rank, std::min(remaining, width - offset % width)};
        offset -= devices * width;
    }
    throw std::out_of_range("Cell column extends past the last GPU stripe");
}
} // namespace BioFVM
