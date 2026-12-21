#include "simulation/cell/reaction_kinetics.h"
#include "simulation/population/phases.h"
#include "simulation/population/state.h"

#include <array>
#include <cmath>

namespace BioFVM
{
namespace
{
KOKKOS_FUNCTION bool react(const resident_chemistry& chemistry, const chemical_profile& profile,
                           cell_slot slot, const intracellular_pool_row& membrane, const reaction_inputs& inputs,
                           real dt, real inverse_step)
{
    std::array<real, chemistry_species_limit> remaining, demand{}, generated{};
    std::array<real, chemistry_reaction_limit> requests;
    for (unsigned int s = 0; s < profile.species_count; ++s)
        remaining[s] = inputs.pools[s];
    for (unsigned int r = 0; r < profile.reaction_count; ++r)
    {
        const auto& reaction = chemistry.reactions[profile.reaction_first + r];
        const auto requested = inputs.request(reaction, chemistry.terms, chemistry.regulators, dt);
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
            if (demand[species] > inputs.pools[species])
                fraction = fmin(fraction, inputs.pools[species] / demand[species]);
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

struct chemistry_clock
{
    resident_lineage lineage;
    double time;
    gpu_cell_id id;
};

KOKKOS_FUNCTION bool advance_replication(const resident_chemistry& chemistry, const chemical_profile& profile,
                                         cell_slot slot, const intracellular_pool_row& membrane,
                                         const reaction_inputs& inputs, real dt, replication_withdrawals& withdrawals,
                                         const chemistry_clock& clock, replication_increment& dna)
{
    const auto& p = profile.replication;
    auto& state = chemistry.replication[slot];
    auto& nucleotide = chemistry.pool(slot, profile.species_first + p.nucleotide, membrane);
    real* analog = p.analog == no_chemical_index ? nullptr :
                   &chemistry.pool(slot, profile.species_first + p.analog, membrane);
    const auto& f = profile.forks;
    if (f.enabled())
    {
        auto& sites = chemistry.forks[slot];
        if (inputs.phase == f.entry || inputs.phase == p.phase)
        {
            const auto rate = sites.firing_rate(f, inputs.pools, inputs.inverse_volume, dt);
            if (!Kokkos::isfinite(rate))
                return false;
            if (inputs.phase == f.entry)
            {
                sites.fill_gaps(f, state, nucleotide, dt, withdrawals.nucleotide);
                if (sites.initiate(f, rate, dt, clock.time))
                    clock.lineage.record_molecular(clock.id, lineage_event_kind::origin_firing, sites.firing_time);
            }
            else if (!sites.blocks_exit(f, p, state))
                sites.finish();
            else
            {
                const bool first = sites.synthesis_time < 0;
                dna = sites.elongate(f, p, state, nucleotide, analog, rate, dt, clock.time, withdrawals);
                if (first && sites.synthesis_time >= 0)
                    clock.lineage.record_molecular(clock.id, lineage_event_kind::synthesis_onset, sites.synthesis_time);
            }
        }
        if (!sites.finite())
            return false;
    }
    else if (inputs.phase == p.phase && state.progress < p.target)
        dna = state.synthesize(p, nucleotide, analog, dt, withdrawals);
    return state.advance_stress(p, dna, dt);
}

KOKKOS_FUNCTION bool advance_substep(const resident_chemistry& chemistry, const chemical_profile& profile,
                                     cell_slot slot, const intracellular_pool_row& membrane,
                                     reaction_inputs inputs, real dt, real inverse_step,
                                     replication_withdrawals& withdrawals, const chemistry_clock& clock)
{
    std::array<real, chemistry_species_limit> supply;
    for (unsigned int s = 0; s < profile.species_count; ++s)
        supply[s] = chemistry.pool(slot, profile.species_first + s, membrane);
    inputs.pools = supply.data();
    inputs.lesions = chemistry.damage ? chemistry.damage[slot].lesions : 0;
    inputs.stress = chemistry.replication ? chemistry.replication[slot].stress : 0;
    if (profile.forks.enabled())
    {
        inputs.stalled = chemistry.forks[slot].stalled;
        inputs.inherited = chemistry.forks[slot].inherited_loci(profile.forks);
    }
    if (profile.reaction_count && !react(chemistry, profile, slot, membrane, inputs, dt, inverse_step))
        return false;

    replication_increment dna{};
    if (profile.replication.phase != no_chemical_index &&
        !advance_replication(chemistry, profile, slot, membrane, inputs, dt, withdrawals, clock, dna))
        return false;
    if (profile.apoptosis.enabled())
    {
        auto& execution = chemistry.apoptosis[slot];
        const bool before = execution.commitment_time < 0;
        if (!execution.advance(profile.apoptosis, &chemistry.internal(slot, 0), real(1e3) / inputs.inverse_volume,
                               dt, clock.time))
            return false;
        if (before && execution.pending())
            clock.lineage.record_molecular(clock.id, lineage_event_kind::apoptosis_commitment, execution.commitment_time);
    }
    if (chemistry.damage)
    {
        auto& damage = chemistry.damage[slot];
        const auto& p = profile.damage;
        damage.advance(p, dna, inputs.modulation(chemistry.regulators, p.induction_regulators),
                       inputs.modulation(chemistry.regulators, p.repair_regulators), dt);
        if (!Kokkos::isfinite(damage.lesions))
            return false;
    }
    return true;
}

struct local_environment
{
    const gpu_cell_location* locations;
    const real* concentrations;
    unsigned int voxels;
    const real* pressure;

    KOKKOS_FUNCTION reaction_inputs sample(cell_slot slot, unsigned int phase, real volume) const
    {
        const auto voxel = locations[slot].diffusion_voxel;
        return {nullptr, real(1e3) / volume, voxel >= 0 ? concentrations + voxel : nullptr,
                voxels, pressure ? pressure[slot] : real(0), 0, 0, phase};
    }
};

void advance_rows(const ExecutionSpace& space, std::size_t work, cell_slot begin, cell_slot rows,
                  resident_chemistry chemistry, intracellular_pools pools, const resident_cell_state* cells,
                  resident_control* control, bool distributed, local_environment environment, real dt,
                  resident_lineage lineage, double time)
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
        auto inputs = environment.sample(slot, cell.phase, cell.total_volume);
        inputs.membrane_contacts = chemistry.membrane_contacts ? chemistry.membrane_contacts[slot] : 0;
        inputs.quiescent = chemistry.checkpoints && chemistry.checkpoints[slot].quiescent;
        replication_withdrawals withdrawals;
        for (unsigned int i = 0; i < profile.substeps; ++i)
        {
            const chemistry_clock clock{lineage, time + double(i) * substep, cell.id};
            if (!advance_substep(chemistry, profile, slot, membrane, inputs, substep, real(1) / dt, withdrawals, clock))
            {
                resident_set_bits(&control->exhausted, invalid_chemistry_amount, distributed);
                return;
            }
        }
    });
}
}

void advance_intracellular_chemistry(gpu_resident_cells& p, real dt, double time)
{
    const auto view = p.view;
    if (!view.chemistry)
        return;
    const auto rows = p.work_rows;
    p.field.devices.dispatch(p.cell_scope, resident_blocks(rows),
        [&](const ExecutionSpace& space, auto first, auto blocks) {
            advance_rows(space, static_cast<std::size_t>(blocks) * resident_block, first * resident_block, rows,
                         view.chemistry, view.intracellular, view.cells, view.control, view.distributed,
                         {view.locations, p.field.concentrations.data(), p.field.p.nv, view.pressure}, dt,
                         view.lineage, time);
        });
}
}
