#pragma once

#include "intracellular.h"
#include "gpu/execution.h"
#include "simulation/cell/replication_state.h"

namespace BioFVM
{
struct resident_chemistry
{
    const chemical_profile* profiles{};
    const chemical_species* species{};
    const chemical_reaction* reactions{};
    const chemical_term* terms{};
    real* amounts{};
    replication_state* replication{};
    unsigned int width{};
    chemical_flux* fluxes{};
    unsigned int flux_width{};
    real* removed{};
    unsigned int membrane_width{};
    bool distributed{};

    PC_HOST_DEVICE unsigned int removed_width() const
    {
        return width + membrane_width + (replication ? 2 : 0) + flux_width;
    }

    KOKKOS_FUNCTION void record_membrane_loss(unsigned int substrate, real amount) const
    {
        if (removed && amount > 0)
            accumulate(removed + width + substrate, amount, distributed);
    }

    KOKKOS_FUNCTION void record_removal(cell_slot slot, const intracellular_pools& membrane) const
    {
        if (!removed)
            return;
        for (unsigned int i = 0; i < width; ++i)
            if (const auto amount = internal(slot, i); amount > 0)
                accumulate(removed + i, amount, distributed);
        for (unsigned int i = 0; i < membrane_width; ++i)
            record_membrane_loss(i, membrane.row(slot)[i]);
        auto offset = width + membrane_width;
        if (replication)
        {
            const auto& state = replication[slot];
            if (state.incorporated > 0)
                accumulate(removed + offset, state.incorporated, distributed);
            if (state.analog_incorporated > 0)
                accumulate(removed + offset + 1, state.analog_incorporated, distributed);
            offset += 2;
        }
        for (unsigned int i = 0; i < flux_width; ++i)
            if (const auto extent = flux(slot, i).extent; extent > 0)
                accumulate(removed + offset + i, extent, distributed);
    }

    PC_HOST_DEVICE chemical_flux& flux(cell_slot slot, unsigned int column) const
    {
        return fluxes[static_cast<std::size_t>(slot) * flux_width + column];
    }

    PC_HOST_DEVICE void clear_rates(cell_slot slot) const
    {
        for (unsigned int i = 0; i < flux_width; ++i)
            flux(slot, i).rate = 0;
    }

    explicit operator bool() const { return profiles != nullptr; }

    PC_HOST_DEVICE real& internal(cell_slot slot, unsigned int column) const
    {
        return amounts[static_cast<std::size_t>(slot) * width + column];
    }

    PC_HOST_DEVICE real& pool(cell_slot slot, unsigned int index, const intracellular_pool_row& membrane) const
    {
        const auto& item = species[index];
        return item.membrane ? membrane.at(item.column) : internal(slot, item.column);
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, unsigned int phase) const
    {
        if (!profiles)
            return;
        for (unsigned int col = 0; col < width; ++col)
            internal(slot, col) = 0;
        for (unsigned int col = 0; col < flux_width; ++col)
            flux(slot, col) = {};
        const auto& profile = profiles[type];
        for (unsigned int i = 0; i < profile.species_count; ++i)
        {
            const auto& item = species[profile.species_first + i];
            if (!item.membrane)
                internal(slot, item.column) = item.initial;
        }
        if (replication)
        {
            const auto& parameters = profile.replication;
            replication[slot] = replication_state::seed(parameters, phase);
        }
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col)
        {
            auto& original = internal(from, col);
            original *= real(0.5);
            internal(to, col) = original;
        }
        for (unsigned int col = 0; col < flux_width; ++col)
        {
            auto& original = flux(from, col);
            original.extent *= real(0.5);
            flux(to, col) = {0, original.extent};
        }
        if (replication)
        {
            replication[from].split();
            replication[to] = replication[from];
        }
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col)
            internal(to, col) = internal(from, col);
        for (unsigned int col = 0; col < flux_width; ++col)
            flux(to, col) = flux(from, col);
        if (replication)
            replication[to] = replication[from];
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (width)
            stream.column(amounts, static_cast<std::size_t>(count) * width);
        if (replication)
            stream.column(replication, count);
        if (flux_width)
            stream.column(fluxes, static_cast<std::size_t>(count) * flux_width);
        if (removed)
            stream.column(removed, removed_width());
    }
};
}
