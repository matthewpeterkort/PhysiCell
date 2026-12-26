#pragma once

#include "gpu/execution.h"

#include <span>
#include <stdexcept>

namespace BioFVM
{
template<class T>
void download_span(std::span<T> destination, std::span<const T> source)
{
    if (destination.size() != source.size())
        throw std::length_error("Mismatched output transfer spans");
    if (!destination.empty())
        download_bytes(destination.data(), source.data(), destination.size_bytes());
}
}
