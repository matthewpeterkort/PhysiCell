#pragma once

#include "simulation/population/metabolic_snapshot.h"

#include <array>

namespace BioFVM
{
// The fixed death model index space is independent of the substrate layout.
class resident_rates
{
    std::array<real*, resident_death_models> death{};
    friend struct rates_binding;

  public:
    PC_HOST_DEVICE bool enabled() const
    {
        for (const auto* column : death)
            if (column) return true;
        return false;
    }

    PC_HOST_DEVICE real read(cell_slot slot, unsigned int model, real fallback) const
    {
        return death[model] ? death[model][slot] : fallback;
    }

    PC_HOST_DEVICE void set_death(cell_slot slot, unsigned int model, real value) const
    {
        if (model < resident_death_models && death[model]) death[model][slot] = value;
    }

    PC_HOST_DEVICE void seed(cell_slot slot, const real* defaults) const
    {
        for (unsigned int d = 0; d < resident_death_models; ++d) set_death(slot, d, defaults[d]);
    }

    PC_HOST_DEVICE void capture(cell_slot slot, resident_cell& cell, const resident_type& type) const
    {
        for (unsigned int d = 0; d < resident_death_models; ++d)
            cell.death_rates[d] = read(slot, d, type.death_rates[d]);
    }

    PC_HOST_DEVICE void copy(cell_slot from, cell_slot to) const
    {
        for (auto* rates : death)
            if (rates) rates[to] = rates[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        for (auto* rates : death) stream.column(rates, count);
    }
};

enum class substrate_seed { defaults, uploaded };

class resident_substrates
{
    const resident_substrate* table{};
    unsigned int* indices{};
    unsigned int width{};
    template<template<class> class> friend struct substrates_binding;

  public:
    using snapshot_type = substrate_snapshot;

    PC_HOST_DEVICE bool enabled() const { return table != nullptr; }
    PC_HOST_DEVICE bool overrides() const { return indices != nullptr; }
    PC_HOST_DEVICE unsigned int fields() const { return width; }
    PC_HOST_DEVICE const resident_substrate& defaults(unsigned int type, unsigned int field) const
    {
        return table[static_cast<std::size_t>(type) * width + field];
    }

    PC_HOST_DEVICE resident_substrate exchange(cell_slot slot, unsigned int type, unsigned int field) const
    {
        const auto profile = indices ? indices[slot] : 0;
        return defaults(profile ? profile - 1 : type, field);
    }

    template<class Upload>
    substrate_seed initialize(const std::vector<unsigned int>& input, cell_slot rows, Upload upload) const
    {
        if (input.empty()) return substrate_seed::defaults;
        if (!indices || input.size() != rows) throw std::invalid_argument("Invalid substrate profile rows");
        upload(indices, input.data(), input.size() * sizeof(unsigned int));
        return substrate_seed::uploaded;
    }

    PC_HOST_DEVICE void seed(cell_slot slot, substrate_seed source) const
    {
        if (source == substrate_seed::defaults) change_type(slot);
    }
    PC_HOST_DEVICE void change_type(cell_slot slot) const { if (indices) indices[slot] = 0; }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (indices) indices[to] = indices[from]; }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Stream> void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (indices) stream.column(indices, rows);
    }

    PC_HOST_DEVICE unsigned int profile(cell_slot slot) const { return indices ? indices[slot] : 0; }

    void capture(snapshot_type& output, const auto& profiles) const { output.profiles = profiles; }
};

struct rate_column
{
    real* values{};
};

class resident_secretion_rates
{
    const rate_column* columns{};
    unsigned int width{};
    template<template<class> class> friend struct secretion_binding;

  public:
    using snapshot_type = secretion_snapshot;

    PC_HOST_DEVICE bool enabled() const { return columns != nullptr; }
    PC_HOST_DEVICE unsigned int fields() const { return width; }
    PC_HOST_DEVICE const real* column(unsigned int field) const
    {
        return field < width ? columns[field].values : nullptr;
    }

    PC_HOST_DEVICE real rate(cell_slot slot, unsigned int type, unsigned int field, bool live,
                             const resident_substrates& profiles) const
    {
        if (const auto* data = column(field)) return data[slot];
        return live ? profiles.defaults(type, field).secretion : real(0);
    }

    PC_HOST_DEVICE void set_secretion(cell_slot slot, unsigned int field, real value) const
    {
        if (field < width && columns[field].values) columns[field].values[slot] = value;
    }

    PC_HOST_DEVICE void stop(cell_slot slot) const
    {
        for (unsigned int s = 0; s < width; ++s) set_secretion(slot, s, 0);
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, const resident_substrates& profiles) const
    {
        for (unsigned int s = 0; s < width; ++s)
            if (column(s)) set_secretion(slot, s, profiles.defaults(type, s).secretion);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot, unsigned int type, const resident_substrates& profiles) const
    {
        seed(slot, type, profiles);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int s = 0; s < width; ++s)
            if (const auto* data = column(s)) set_secretion(to, s, data[from]);
    }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    // Device descriptors cannot be dereferenced by the host. Use their retained mirror.
    template<class Stream>
    void checkpoint(Stream& stream, cell_slot rows, const auto& storage, unsigned int fields) const
    {
        constexpr unsigned int legacy_width = 8;
        for (unsigned int s = 0; s < std::max(legacy_width, fields); ++s)
            stream.column(s < width ? storage.column(s) : nullptr, rows);
    }

    template<class Gather>
    void capture(snapshot_type& output, unsigned int records, const auto& storage, Gather gather) const
    {
        output.columns.resize(width);
        for (unsigned int s = 0; s < width; ++s)
        {
            const auto* data = storage.column(s);
            auto& saved = output.columns[s];
            saved.resize(data ? records : 0);
            if (!saved.empty()) gather(data, std::span{saved});
        }
    }
};
}
