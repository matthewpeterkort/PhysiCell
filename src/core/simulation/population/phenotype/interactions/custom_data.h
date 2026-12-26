#pragma once

#include "simulation/population/custom_data_program.h"

namespace BioFVM
{
enum class custom_seed { defaults, uploaded };

class resident_custom_data
{
    template<template<class> class> friend struct custom_data_binding;
    real* values{};
    const real* defaults{};
    const unsigned char* conserved{};
    unsigned int stride{};

    PC_HOST_DEVICE real* row(cell_slot slot) const
    {
        return values + static_cast<std::size_t>(slot) * stride;
    }

  public:
    using snapshot_type = resident_custom_data_snapshot;
    PC_HOST_DEVICE bool enabled() const { return stride != 0; }
    unsigned int width() const { return stride; }

    template<class Upload>
    custom_seed initialize(std::span<const real> input, cell_slot rows, Upload upload) const
    {
        if (input.empty()) return custom_seed::defaults;
        if (input.size() != static_cast<std::size_t>(rows) * stride)
            throw std::invalid_argument("Custom values do not match the initial population");
        upload(values, input.data(), input.size_bytes());
        return custom_seed::uploaded;
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, custom_seed source) const
    {
        if (source == custom_seed::uploaded) return;
        for (unsigned int i = 0; i < stride; ++i)
            row(slot)[i] = defaults[static_cast<std::size_t>(type) * stride + i];
    }

    PC_HOST_DEVICE real read(cell_slot slot, unsigned int index) const { return row(slot)[index]; }
    PC_HOST_DEVICE void apply_rule(cell_slot slot, unsigned int index, real result) const
    {
        row(slot)[index] = result;
    }

    PC_HOST_DEVICE void divide(cell_slot parent, cell_slot daughter) const
    {
        for (unsigned int i = 0; i < stride; ++i)
        {
            if (conserved[i]) row(parent)[i] *= real(0.5);
            row(daughter)[i] = row(parent)[i];
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int i = 0; i < stride; ++i)
            row(to)[i] = row(from)[i];
    }

    PC_HOST_DEVICE void change_type(cell_slot slot, unsigned int type) const
    {
        for (unsigned int i = 0; i < stride; ++i)
            if (!conserved[i]) row(slot)[i] = defaults[static_cast<std::size_t>(type) * stride + i];
    }

    PC_HOST_DEVICE void ingest(cell_slot source, cell_slot target) const
    {
        for (unsigned int i = 0; i < stride; ++i)
            if (conserved[i]) row(source)[i] += row(target)[i];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        stream.column(values, static_cast<std::size_t>(rows) * stride);
    }

    template<class Download> void capture(snapshot_type& output, cell_slot rows, Download download) const
    {
        output.values.resize(static_cast<std::size_t>(rows) * stride);
        if (!output.values.empty()) download(output.values.data(), values, output.values.size() * sizeof(real));
    }
};
}
