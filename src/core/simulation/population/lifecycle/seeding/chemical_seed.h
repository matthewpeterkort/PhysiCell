#pragma once

#include "simulation/intracellular/device/profile.h"

#include "simulation/cell/replication/repair/damage.h"
#include "simulation/population/lifecycle/seeding/initial_measurement.h"
#include "simulation/cell/replication/state.h"
#include "simulation/cell/fate/mitosis/progression.h"

namespace BioFVM
{
struct chemical_seed
{
    const chemical_profile& profile;
    const chemical_species* species;
    real* internal;
    real* membrane;
    replication_state* replication;
    dna_damage_state* damage;
    const lesion_parameters* classes{};
    lesion_value* counts{};
    mitotic_progression* mitosis{};
    unsigned int measured_free = no_chemical_index;

    template<class State>
    PC_HOST_DEVICE static chemical_seed borrow(const State& state, cell_slot slot, unsigned type, real* membrane)
    {
        return {state.reaction_tables.profiles[type], state.reaction_tables.species,
                state.pools.row(slot), membrane,
                state.replication.enabled() ? &state.replication.at(slot) : nullptr,
                state.dna_damage.enabled() ? &state.dna_damage.at(slot) : nullptr,
                state.lesions.parameters(), state.lesions.row(slot),
                state.mitosis.enabled() ? &state.mitosis.at(slot) : nullptr};
    }

    PC_HOST_DEVICE void finish(unsigned int phase) const
    {
        const auto& p = profile.mitosis;
        if (!p.enabled()) return;
        if (phase == p.phase)
            mitosis->unattached = measured_free == no_chemical_index ? mitosis->units : measured_free;
        replication->progress = mitosis->target(p, replication->progress);
    }

    PC_HOST_DEVICE void assign(const initial_measurement& item)
    {
        switch (item.quantity)
        {
        case measured_quantity::pool:
        {
            const auto& pool = species[profile.species_first + item.index];
            (pool.membrane ? membrane : internal)[pool.column] = item.value;
            break;
        }
        case measured_quantity::chromosomes: mitosis->units = static_cast<unsigned int>(item.value); break;
        case measured_quantity::unattached: measured_free = static_cast<unsigned int>(item.value); break;
        case measured_quantity::merotelic: mitosis->merotelic = static_cast<unsigned int>(item.value); break;
        case measured_quantity::progress: replication->progress = item.value * profile.replication.target; break;
        case measured_quantity::analog: replication->analog_incorporated = item.value; break;
        case measured_quantity::nucleotide: replication->incorporated = item.value; break;
        case measured_quantity::named_lesions:
            counts[classes[profile.lesion_first + item.index].column].count = item.value;
            break;
        case measured_quantity::lesions: damage->lesions = item.value; break;
        case measured_quantity::secretion:
        case measured_quantity::plate_area:
        case measured_quantity::plate_traction:
        case measured_quantity::plate_gap:
        case measured_quantity::plate_attached:
        case measured_quantity::phase:
        case measured_quantity::elapsed: break;
        }
    }
};
}
