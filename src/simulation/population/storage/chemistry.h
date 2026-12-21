#pragma once

#include "intracellular.h"
#include "gpu/execution.h"
#include "simulation/cell/dna_damage.h"
#include "simulation/cell/random.h"
#include "simulation/cell/molecular_checkpoint.h"
#include "simulation/cell/replication_forks.h"
#include "simulation/cell/intrinsic_apoptosis.h"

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
    const chemical_regulator* regulators{};
    dna_damage_state* damage{};
    molecular_checkpoint* checkpoints{};
    replication_forks* forks{};
    intrinsic_apoptosis* apoptosis{};
    unsigned int* membrane_contacts{};

    PC_HOST_DEVICE unsigned int* begin_contacts(cell_slot slot) const
    {
        if (!membrane_contacts)
            return nullptr;
        membrane_contacts[slot] = 0;
        return membrane_contacts + slot;
    }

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

    PC_HOST_DEVICE void reset_checkpoint(cell_slot slot, unsigned int type, unsigned int phase, real volume) const
    {
        if (!checkpoints)
            return;
        const auto& gate = profiles[type].checkpoint;
        checkpoints[slot] = phase == gate.phase ?
            molecular_checkpoint::seed(gate, internal(slot, gate.activity_column), volume) : molecular_checkpoint{};
    }

    PC_HOST_DEVICE void enter_phase(cell_slot slot, unsigned int type, unsigned int phase, real volume) const
    {
        reset_checkpoint(slot, type, phase, volume);
        if (replication && phase == profiles[type].replication.phase)
            replication[slot].start_round();
    }

    PC_HOST_DEVICE void stop_cycle(cell_slot slot) const
    {
        if (checkpoints)
            checkpoints[slot] = {};
    }

    // One draw per biological lifetime, independent of the substep at which
    // the enzyme first appears. Every division creates one new, unique ID.
    PC_HOST_DEVICE void start_lifetime(cell_slot slot, unsigned int type, unsigned int seed,
                                       gpu_cell_id birth, unsigned int sister) const
    {
        const auto draw = [=](unsigned int purpose) {
            const auto bits = cell_random_bits(seed, 0, birth, purpose, sister);
            return (double(bits >> 32) + 0.5) * 0x1.0p-32;
        };
        if (forks && profiles[type].forks.enabled())
            forks[slot].arm(draw(41));
        if (apoptosis)
            apoptosis[slot].arm(profiles[type].apoptosis, draw(42));
    }

    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int type, unsigned int phase, real volume,
                             unsigned int seed, gpu_cell_id id) const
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
        if (forks)
            forks[slot] = replication_forks::seed(profile.forks, phase == profile.replication.phase);
        if (apoptosis)
            apoptosis[slot] = {};
        begin_contacts(slot);
        start_lifetime(slot, type, seed, id, 0);
        if (damage)
            damage[slot] = {profile.damage.initial};
        reset_checkpoint(slot, type, phase, volume);
    }

    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, unsigned int type,
                               unsigned int seed, gpu_cell_id birth) const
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
        const bool reverse = forks && profiles[type].forks.enabled() && cell_random(seed, 0, birth, 43, 0) < real(0.5);
        if (damage)
        {
            const auto share = profiles[type].damage.daughter_fraction;
            damage[to] = damage[from].split(reverse ? real(1) - share : share);
        }
        if (forks)
            forks[to] = forks[from].split(profiles[type].forks, reverse);
        if (apoptosis)
        {
            // The per-lifetime structural target is renewed at cytokinesis.
            apoptosis[from] = {};
            apoptosis[to] = {};
        }
        start_lifetime(from, type, seed, birth, 1);
        start_lifetime(to, type, seed, birth, 0);
        begin_contacts(from);
        begin_contacts(to);
        if (checkpoints)
            checkpoints[to] = checkpoints[from];
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        for (unsigned int col = 0; col < width; ++col)
            internal(to, col) = internal(from, col);
        for (unsigned int col = 0; col < flux_width; ++col)
            flux(to, col) = flux(from, col);
        if (replication)
            replication[to] = replication[from];
        if (damage)
            damage[to] = damage[from];
        if (forks)
            forks[to] = forks[from];
        if (apoptosis)
            apoptosis[to] = apoptosis[from];
        if (membrane_contacts)
            membrane_contacts[to] = membrane_contacts[from];
        if (checkpoints)
            checkpoints[to] = checkpoints[from];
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
        if (damage)
            stream.column(damage, count);
        if (checkpoints)
            stream.column(checkpoints, count);
        if (forks)
            stream.column(forks, count);
        if (apoptosis)
            stream.column(apoptosis, count);
        if (membrane_contacts)
            stream.column(membrane_contacts, count);
    }
};
}
