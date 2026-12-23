#include "simulation/cell/chemical_allocation.h"
#include "simulation/population/phases.h"
#include "simulation/population/state.h"

#include <array>
#include <cmath>

namespace BioFVM
{
namespace
{
struct reaction_environment
{
    real volume, atp_rate;
};

KOKKOS_FUNCTION bool react(const resident_chemistry& chemistry, const chemical_profile& profile,
                           cell_slot slot, const intracellular_pool_row& membrane, const reaction_inputs& inputs,
                           real dt, real inverse_step, chemical_workspace w, reaction_environment environment,
                           unsigned int seed, std::uint64_t event, gpu_cell_id cell)
{
    const auto& program = profile.synthesis;
    const reaction_batch batch{profile.reaction_count ? chemistry.reactions + profile.reaction_first : nullptr,
                               chemistry.terms, profile.reaction_count, profile.species_count, profile.forks.loading};
    synthesis_step step;
    auto* variation = chemistry.variation ? chemistry.variation + static_cast<std::size_t>(slot) * chemistry.variation_width : nullptr;
    if (!step.allocate(batch, w, program, inputs, chemistry.regulators, dt, environment.volume, environment.atp_rate,
                       seed, event, cell, variation, chemistry.variation_width) ||
        !step.products(batch, w, program))
        return false;
    for (unsigned int i = 0; program.counted && i < profile.species_count; ++i)
        if (chemistry.species[profile.species_first + i].counted)
        {
            std::uint64_t count{};
            if (!molecule_events::molecules(w.remaining[i], count) ||
                !molecule_events::amount(count, w.remaining[i]))
                return false;
        }
    if (profile.flux_first != no_chemical_index)
    {
        for (unsigned int r = 0; r < batch.count; ++r)
            if (!chemistry.record_extent(slot, profile.flux_first + r, w.requests[r], inverse_step))
                return false;
        if (program.enabled())
        {
            const auto& budget = step.energy;
            const real amounts[]{budget.recharged, budget.potential - budget.recharged,
                                 budget.paid, budget.unmet, step.capacity};
            for (unsigned int i = 0; i < 5; ++i)
                if (!chemistry.record_extent(slot, profile.flux_first + batch.count + i, amounts[i], inverse_step))
                    return false;
        }
    }
    if (program.solid_yield > 0)
    {
        auto& growth = chemistry.growth[slot];
        growth.incorporate(program.solid_yield, step.structural_residues);
        if (!Kokkos::isfinite(growth.pending))
            return false;
    }
    if (program.memory_min > 0)
        chemistry.maintenance[slot].advance(step.energy, dt, program.memory_min);
    for (unsigned int s = 0; s < profile.species_count; ++s)
        chemistry.pool(slot, profile.species_first + s, membrane) = w.remaining[s];
    return true;
}

struct chemistry_clock
{
    resident_lineage lineage;
    double time;
    gpu_cell_id id;
    unsigned int seed;
    std::uint64_t event;
};

KOKKOS_FUNCTION bool advance_replication(const resident_chemistry& chemistry, const chemical_profile& profile,
                                         cell_slot slot, const intracellular_pool_row& membrane,
                                         const reaction_inputs& inputs, real dt, replication_withdrawals& withdrawals,
                                         const chemistry_clock& clock, replication_increment& dna)
{
    const auto p = chemistry.round_parameters(slot, profile);
    auto& state = chemistry.replication[slot];
    auto& nucleotide = chemistry.pool(slot, profile.species_first + p.nucleotide, membrane);
    real* analog = p.analog == no_chemical_index ? nullptr :
                   &chemistry.pool(slot, profile.species_first + p.analog, membrane);
    if (!(p.target > 0)) return state.advance_stress(p, {}, dt);
    const auto& f = profile.forks;
    if (f.enabled())
    {
        auto& sites = chemistry.forks[slot];
        fork_response_step response;
        if (f.responds())
        {
            response = {&chemistry.response[slot], &chemistry.internal(slot, 0), chemistry.terms, inputs.inverse_volume,
                inputs.modulation(chemistry.regulators, f.tolerance.regulators),
                inputs.modulation(chemistry.regulators, f.tolerance.extension_regulators),
                inputs.modulation(chemistry.regulators, f.repriming.regulators),
                inputs.modulation(chemistry.regulators, f.remodeling.regulators),
                &chemistry.fork_recovery[slot].residual,
                inputs.modulation(chemistry.regulators, f.cleavage.regulators)};
            if (f.tolerance.handoff) response.handoff = &chemistry.handoff[slot];
        }
        else if (f.polymerase.enabled())
        {
            response.pools = &chemistry.internal(slot, 0);
            response.inverse_volume = inputs.inverse_volume;
        }
        if (inputs.phase == f.entry || inputs.phase == p.phase)
        {
            const auto licensed = f.loading.enabled() ?
                f.loading.available(chemistry.internal(slot, f.loading.loaded_column), f.origins) : f.origins;
            const auto rate = sites.firing_rate(f, inputs.pools, inputs.inverse_volume, dt) *
                              inputs.modulation(chemistry.regulators, f.firing_regulators);
            if (!Kokkos::isfinite(rate))
                return false;
            if (inputs.phase == f.entry)
            {
                sites.fill_gaps(f, state, nucleotide, dt, withdrawals, response);
                if (response.state) response.fill_inherited(f, state, nucleotide, dt, withdrawals);
                if ((!response.state || !response.state->inherited) && licensed >= f.loading.minimum && sites.initiate(licensed, rate, dt, clock.time))
                    clock.lineage.record_molecular(clock.id, lineage_event_kind::origin_firing, sites.firing_time);
            }
            else if (!sites.blocks_exit(f, p, state, response.state))
            {
                if (response.state) response.close(f);
                sites.finish();
                if (f.recovery.enabled)
                    chemistry.fork_recovery[slot].finish();
            }
            else
            {
                const bool first = sites.synthesis_time < 0;
                fork_exit_modulation modulation;
                if (sites.stalled > 0)
                    modulation = {inputs.modulation(chemistry.regulators, f.restart_regulators),
                                  inputs.modulation(chemistry.regulators, f.collapse_regulators)};
                auto* recovery = f.recovery.enabled ? &chemistry.fork_recovery[slot] : nullptr;
                fork_recovery_step repair;
                if (f.label_at_min >= 0) repair.label = &chemistry.labels[slot];
                if (recovery && (recovery->analog_blocked > 0 || (f.delayed && response.state->pending > 0)) &&
                    f.recovery.excised_analog != no_chemical_index)
                {
                    repair.excised_analog = &chemistry.pool(slot, profile.species_first + f.recovery.excised_analog,
                                                           membrane);
                    repair.repair_activity = inputs.modulation(chemistry.regulators, f.recovery.repair_regulators);
                }
                dormant_origin_step dormant;
                if (const auto& local = f.dormant_origins; local.enabled() && sites.stalled > 0)
                {
                    dormant.rate = local.firing_per_mM_min * inputs.pools[local.kinase] * inputs.inverse_volume *
                                   inputs.modulation(chemistry.regulators, local.regulators);
                    if (!Kokkos::isfinite(dormant.rate))
                        return false;
                    dormant.fired = &chemistry.dormant_origins[slot];
                }
                dna = sites.elongate(f, p, state, nucleotide, analog, licensed, rate, dt, clock.time, withdrawals,
                                     modulation, recovery, repair, dormant, response);
                if (response.state && !response.state->finite()) return false;
                if (response.handoff && !response.handoff->finite()) return false;
                if (repair.label && !sites.active && !sites.stalled) repair.label->finish();
                if (recovery && (!recovery->finite() ||
                    (repair.excised_analog && !Kokkos::isfinite(*repair.excised_analog))))
                    return false;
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
                                     replication_withdrawals& withdrawals, const chemistry_clock& clock,
                                     chemical_workspace w, reaction_environment environment)
{
    const auto& repair = profile.forks.recovery;
    if (repair.excised_analog != no_chemical_index)
        chemistry.fork_recovery[slot].residual.refresh(
            chemistry.pool(slot, profile.species_first + profile.replication.nucleotide, membrane),
            chemistry.internal(slot, repair.product_column));
    for (unsigned int s = 0; s < profile.species_count; ++s)
        w.opening[s] = chemistry.pool(slot, profile.species_first + s, membrane);
    if (profile.locus_first != profile.locus_end)
    {
        inputs.chromatin = chemistry.occupancy(slot);
        inputs.loci = chemistry.loci;
    }
    inputs.pools = w.opening;
    if (profile.synthesis.memory_min > 0)
        inputs.maintenance_shortfall = chemistry.maintenance[slot].fraction;
    if (profile.lesion_first != profile.lesion_end)
    {
        inputs.classes = chemistry.classes + profile.lesion_first;
        inputs.damage_by_class = chemistry.counts(slot);
    }
    inputs.lesions = chemistry.damage ? chemistry.damage[slot].lesions : 0;
    inputs.stress = chemistry.replication ? chemistry.replication[slot].stress : 0;
    if (profile.forks.enabled())
    {
        inputs.stalled = chemistry.forks[slot].stalled;
        inputs.inherited = chemistry.forks[slot].inherited_loci(profile.forks);
    }
    if (profile.mitosis.enabled())
    {
        const auto& p = profile.mitosis;
        auto& spindle = chemistry.mitosis[slot];
        inputs.lacks_template = spindle.units == 0;
        inputs.unattached_units = real(spindle.unattached);
        inputs.chromosome_imbalance = spindle.imbalance(p);
        inputs.missegregated_units = real(spindle.errors);
        if (inputs.phase == p.phase)
        {
            const auto factor = [&](regulator_range r) { return inputs.modulation(chemistry.regulators, r); };
            const auto interval = spindle_interval::integrate(p.attachment * factor(p.attachment_regulators),
                p.detachment, p.merotely * factor(p.merotely_regulators), p.correction * factor(p.correction_regulators), dt);
            if (!spindle.advance(interval, p.failure * factor(p.failure_regulators), clock.seed, clock.event, clock.id))
                return false;
        }
    }
    if ((profile.reaction_count || profile.synthesis.enabled()) &&
        !react(chemistry, profile, slot, membrane, inputs, dt, inverse_step, w, environment,
               clock.seed, clock.event, clock.id))
        return false;

    replication_increment dna{};
    if (profile.replication.phase != no_chemical_index &&
        !advance_replication(chemistry, profile, slot, membrane, inputs, dt, withdrawals, clock, dna))
        return false;
    for (auto i = profile.locus_first; i < profile.locus_end; ++i)
    {
        const auto& locus = chemistry.loci[i];
        auto& occupancy = chemistry.occupancy(slot)[locus.column];
        real coverage{};
        const auto target = chemistry.round_parameters(slot, profile).target;
        if (target > 0)
        {
            const auto resected = profile.forks.responds() ?
                chemistry.response[slot].resected * profile.forks.fmol_per_bp : real(0);
            const auto first_pass = chemistry.replication[slot].progress + resected;
            coverage = fmin(real(1), first_pass / target);
            const real prior = fmax(real(0), (first_pass - dna.synthesized - dna.analog) / target);
            occupancy.covered = fmax(occupancy.covered, fmin(real(1), prior));
        }
        occupancy.advance(locus, inputs.modulation(chemistry.regulators, locus.writer),
                          inputs.modulation(chemistry.regulators, locus.eraser), dt, coverage);
    }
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
    if (inputs.classes && !chemistry.ledger(slot, profile).advance(
            dna, inputs, chemistry.regulators, chemistry.width ? &chemistry.internal(slot, 0) : nullptr, dt))
        return false;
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
    volume_column volumes;
    atp_fluxes atp;
    metabolic_fluxes fluxes;
    const cell_footprint* footprints;

    KOKKOS_FUNCTION reaction_inputs sample(cell_slot slot, unsigned int phase, real volume) const
    {
        const auto voxel = locations[slot].diffusion_voxel;
        return {nullptr, real(1e3) / volume, voxel >= 0 ? concentrations + voxel : nullptr,
                voxels, pressure ? pressure[slot] : real(0), 0, 0, phase};
    }
};

template<bool large>
void advance_rows(const ExecutionSpace& space, std::size_t work, cell_slot begin, cell_slot rows,
                  resident_chemistry chemistry, intracellular_pools pools, const resident_cell_state* cells,
                  resident_control* control, bool distributed, local_environment environment, real dt,
                  resident_lineage lineage, double time, unsigned int seed, std::uint64_t event,
                  real* scratch, std::size_t stride)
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
        const auto& program = profile.synthesis;
        if (program.enabled() && !cell.active)
            return;
        reaction_environment env{cell.total_volume, 0};
        if (program.solid_basis)
        {
            const auto& volume = environment.volumes[slot];
            env.volume = volume.nuclear_solid + volume.cytoplasmic_solid;
        }
        if (program.coupled())
            env.atp_rate = environment.atp.values(slot, cell.type, environment.fluxes.row(slot)).total;
        std::array<real, large ? 0 : chemical_workspace::local_values> local;
        const auto workspace = chemical_workspace::row(large ? scratch + flat * stride : local.data(),
                                                        profile.species_count, profile.reaction_count, profile.synthesis.counted);
        const auto membrane = pools.width ? pools.row(slot) : intracellular_pool_row{nullptr};
        const auto substep = dt / profile.substeps;
        auto inputs = environment.sample(slot, cell.phase, cell.total_volume);
        if (lineage.ancestry)
            inputs.generation = lineage.ancestry[slot].generation;
        inputs.traction = environment.footprints ? environment.footprints[slot].traction : 0;
        inputs.membrane_contacts = chemistry.membrane_contacts ? chemistry.membrane_contacts[slot] : 0;
        inputs.quiescent = chemistry.checkpoints && chemistry.checkpoints[slot].quiescent;
        auto* residual = chemistry.roundoff && !profile.forks.enabled() &&
                               profile.replication.target > 0 && cell.phase == profile.replication.phase ?
                               chemistry.roundoff + slot : nullptr;
        replication_withdrawals withdrawals{residual ? *residual : replication_roundoff{}};
        if (profile.forks.nucleotide_count)
        {
            withdrawals.additional = {chemistry.terms + profile.forks.nucleotide_first,
                                      &chemistry.internal(slot, 0), workspace.additional,
                                      profile.forks.nucleotide_count, profile.replication.target};
        }
        for (unsigned int i = 0; i < profile.substeps; ++i)
        {
            const chemistry_clock clock{lineage, time + double(i) * substep, cell.id, seed, event * profile.substeps + i};
            if (!advance_substep(chemistry, profile, slot, membrane, inputs, substep, real(1) / dt, withdrawals, clock, workspace, env))
            {
                resident_set_bits(&control->exhausted, invalid_chemistry_amount, distributed);
                return;
            }
        }
        if (residual) *residual = withdrawals;
    });
}
}

void advance_intracellular_chemistry(gpu_resident_cells& p, real dt, double time)
{
    const auto view = p.view;
    if (!view.chemistry)
        return;
    const auto rows = static_cast<std::size_t>(p.work_rows);
    const auto stride = p.chemical_stride;
    const auto batch = stride ? p.chemical_scratch.capacity() / stride : rows;
    const local_environment environment{view.locations, p.field.concentrations.data(), p.field.p.nv,
                                        view.pressure, view.volumes, view.atp_rates, view.metabolism, view.footprints};
    for (std::size_t base = 0; base < rows; base += batch)
    {
        const auto count = std::min(rows - base, batch);
        p.field.devices.dispatch(p.cell_scope, resident_blocks(count),
            [&](const ExecutionSpace& space, auto first, auto blocks) {
                const auto offset = static_cast<std::size_t>(first) * resident_block;
                const auto work = std::min(count - offset, static_cast<std::size_t>(blocks) * resident_block);
                const auto launch = [&]<bool large>() {
                    auto* scratch = large ? p.chemical_scratch.data() + offset * stride : nullptr;
                    advance_rows<large>(space, work, base + offset, base + count, view.chemistry,
                                        view.intracellular, view.cells, view.control, view.distributed,
                                        environment, dt, view.lineage, time, view.seed, p.diffusion_epoch, scratch, stride);
                };
                if (stride)
                    launch.template operator()<true>();
                else
                    launch.template operator()<false>();
            });
    }
}
}
