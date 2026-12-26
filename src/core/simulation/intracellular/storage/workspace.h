#pragma once

#include <algorithm>
#include <string>

#include "simulation/contracts/binding.h"
#include "simulation/primitives/allocation/workspace.h"

namespace BioFVM
{
template<class T> class device_buffer;

template<template<class> class Buffer = device_buffer>
class chemistry_workspace_storage
{
    Buffer<real> scratch;
    std::size_t stride{};

  public:
    using host_lifetime = population_workspace;

    void reset() { stride = 0; }
    void reserve(std::size_t width, std::size_t slots, std::size_t free_bytes)
    {
        reset();
        if (width <= primitives::chemical_workspace::local_values) return;
        constexpr std::size_t max_bytes = 32u * 1024u * 1024u;
        const auto bytes = std::min(max_bytes, free_bytes / 16);
        const auto rows = bytes / sizeof(real) / width;
        if (!rows)
            throw std::length_error("Chemistry row needs " + std::to_string(width * sizeof(real)) +
                                    " scratch bytes, budget is " + std::to_string(bytes));
        scratch.reserve(std::min(rows, slots) * width);
        stride = width;
    }

    std::size_t width() const { return stride; }
    std::size_t batch(std::size_t rows) const { return stride ? scratch.capacity() / stride : rows; }
    std::size_t bytes() const { return scratch.capacity() * sizeof(real); }
    real* row(std::size_t offset) const { return scratch.data() + offset * stride; }
};
}
