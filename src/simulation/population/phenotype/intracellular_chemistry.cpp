#include "simulation/population/phases.h"
#include "simulation/population/state.h"

#include <array>
#include <cmath>

namespace BioFVM
{
namespace
{
KOKKOS_FUNCTION real reaction_amount(const chemical_reaction& reaction, const real* pools, real inverse_volume, real dt)
{
    auto rate = reaction.rate;
    if (reaction.law == chemical_rate::first_order)
        rate *= pools[reaction.driver];
    if (reaction.law == chemical_rate::saturation)
    {
        const auto concentration = pools[reaction.driver] * inverse_volume;
        rate *= concentration > 0 ? real(1) / (real(1) + reaction.half / concentration) : real(0);
    }
    if (reaction.inhibitor != no_chemical_index)
        rate /= 1 + pools[reaction.inhibitor] * inverse_volume / reaction.inhibition_half;
    return rate * dt;
}

KOKKOS_FUNCTION bool react(const resident_chemistry& chemistry, const chemical_profile& profile,
                           cell_slot slot, const intracellular_pool_row& membrane, real inverse_volume, real dt, real inverse_step)
{
    std::array<real, chemistry_species_limit> supply, remaining, demand{}, generated{};
    std::array<real, chemistry_reaction_limit> requests;
    for (unsigned int s = 0; s < profile.species_count; ++s)
        remaining[s] = supply[s] = chemistry.pool(slot, profile.species_first + s, membrane);
    for (unsigned int r = 0; r < profile.reaction_count; ++r)
    {
        const auto& reaction = chemistry.reactions[profile.reaction_first + r];
        const auto requested = reaction_amount(reaction, supply.data(), inverse_volume, dt);
        if (!Kokkos::isfinite(requested))
            return false;
        requests[r] = requested;
        for (auto i = reaction.first; i < reaction.products; ++i)
        {
            const auto& term = chemistry.terms[i];
            demand[term.species] += requested * term.coefficient;
        }
    }
    for (unsigned int s = 0; s < profile.species_count; ++s)
        if (!Kokkos::isfinite(demand[s]))
            return false;
    for (unsigned int r = 0; r < profile.reaction_count; ++r)
    {
        const auto& reaction = chemistry.reactions[profile.reaction_first + r];
        real fraction = 1;
        for (auto i = reaction.first; i < reaction.products; ++i)
        {
            const auto species = chemistry.terms[i].species;
            if (demand[species] > supply[species])
                fraction = fmin(fraction, supply[species] / demand[species]);
        }
        const auto achieved = requests[r] * fraction;
        if (profile.flux_first != no_chemical_index)
        {
            auto& flux = chemistry.flux(slot, profile.flux_first + r);
            flux.rate += achieved * inverse_step;
            flux.extent += achieved;
            if (!Kokkos::isfinite(flux.rate) || !Kokkos::isfinite(flux.extent))
                return false;
        }
        for (auto i = reaction.first; i < reaction.products; ++i)
        {
            const auto& term = chemistry.terms[i];
            remaining[term.species] -= achieved * term.coefficient;
        }
        for (auto i = reaction.products; i < reaction.end; ++i)
        {
            const auto& term = chemistry.terms[i];
            generated[term.species] += achieved * term.coefficient;
        }
    }
    for (unsigned int s = 0; s < profile.species_count; ++s)
    {
        const auto amount = fmax(real(0), remaining[s]) + generated[s];
        if (!Kokkos::isfinite(amount))
            return false;
        chemistry.pool(slot, profile.species_first + s, membrane) = amount;
    }
    return true;
}

KOKKOS_FUNCTION bool replicate(const resident_chemistry& chemistry, const chemical_profile& profile, cell_slot slot,
                               unsigned int phase, const intracellular_pool_row& membrane, real dt)
{
    const auto& parameters = profile.replication;
    if (parameters.phase == no_chemical_index)
        return true;
    auto& state = chemistry.replication[slot];
    real added_stress = 0;
    if (phase == parameters.phase && state.progress < parameters.target)
    {
        auto& nucleotide = chemistry.pool(slot, profile.species_first + parameters.nucleotide, membrane);
        real* analog = parameters.analog == no_chemical_index ? nullptr :
            &chemistry.pool(slot, profile.species_first + parameters.analog, membrane);
        const auto attempts = parameters.rate * dt;
        const auto remaining = parameters.target - state.progress;
        const auto competition = analog ? *analog * parameters.analog_weight : real(0);
        const auto analog_fraction = competition > 0 ? real(1) / (real(1) + nucleotide / competition) : real(0);
        const auto normal_requested = attempts * (1 - analog_fraction);
        const auto incorporated = fmin(remaining, fmin(nucleotide, normal_requested));
        const bool completed = incorporated >= remaining;
        // Once the last normal site is filled, the unused portion of the
        // interval cannot incorporate either species.
        const auto demand = completed ? attempts * (remaining / normal_requested) : attempts;
        const auto lesions = analog ? fmin(*analog, demand * analog_fraction) : real(0);
        nucleotide -= incorporated;
        if (analog)
            *analog -= lesions;
        state.progress = completed ? parameters.target : state.progress + incorporated;
        state.incorporated += incorporated;
        state.analog_incorporated += lesions;
        added_stress = lesions * parameters.analog_stress +
                       fmax(real(0), demand - incorporated - lesions) * parameters.shortage_stress;
    }
    const auto initial = state.stress;
    state.stress = (initial + added_stress) / (1 + dt * parameters.repair);
    if (parameters.arrest > 0)
    {
        if (state.arrested)
            state.arrested = state.stress > parameters.recovery;
        else
            state.arrested = state.stress >= parameters.arrest;
    }
    state.death_hazard += (initial * real(0.5) + state.stress * real(0.5)) * dt * parameters.death_rate;
    return Kokkos::isfinite(state.incorporated) && Kokkos::isfinite(state.analog_incorporated) &&
           Kokkos::isfinite(state.stress) && Kokkos::isfinite(state.death_hazard);
}

void advance_rows(const ExecutionSpace& space, std::size_t work, cell_slot begin, cell_slot rows,
                  resident_chemistry chemistry, intracellular_pools pools, const resident_cell_state* cells,
                  resident_control* control, bool distributed, real dt)
{
    Kokkos::parallel_for("resident_intracellular_chemistry", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = begin + flat;
        if (slot >= rows || slot >= control->count || control->exhausted)
            return;
        chemistry.clear_rates(slot);
        const auto& cell = cells[slot];
        if (cell.death >= 0 || cell.outside || !(cell.total_volume > 0))
            return;
        const auto& profile = chemistry.profiles[cell.type];
        if (!profile.species_count)
            return;
        const auto membrane = pools.width ? pools.row(slot) : intracellular_pool_row{nullptr};
        const auto substep = dt / profile.substeps;
        const auto inverse_volume = real(1e3) / cell.total_volume;
        for (unsigned int i = 0; i < profile.substeps; ++i)
        {
            if ((profile.reaction_count &&
                 !react(chemistry, profile, slot, membrane, inverse_volume, substep, real(1) / dt)) ||
                !replicate(chemistry, profile, slot, cell.phase, membrane, substep))
            {
                resident_set_bits(&control->exhausted, invalid_chemistry_amount, distributed);
                return;
            }
        }
    });
}
}

void advance_intracellular_chemistry(gpu_resident_cells& p, real dt)
{
    const auto view = p.view;
    if (!view.chemistry)
        return;
    const auto rows = p.work_rows;
    p.field.devices.dispatch(p.cell_scope, resident_blocks(rows),
        [&](const ExecutionSpace& space, auto first, auto blocks) {
            advance_rows(space, static_cast<std::size_t>(blocks) * resident_block, first * resident_block, rows,
                         view.chemistry, view.intracellular, view.cells, view.control, view.distributed, dt);
        });
}
}
