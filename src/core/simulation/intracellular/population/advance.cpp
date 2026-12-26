#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/phases.h"
#include "simulation/population/state.h"
#include "simulation/intracellular/population/commit.h"
#include "simulation/population/phenotype/replication/advance.h"
#include "simulation/population/phenotype/cycle/spindle.h"
#include "simulation/population/phenotype/expression/chromatin.h"
#include "simulation/population/phenotype/fate/apoptosis.h"
#include "simulation/population/phenotype/replication/repair.h"
#include <array>
#include <cmath>

namespace BioFVM
{
namespace
{
KOKKOS_FUNCTION bool advance_substep(resident_chemistry& chemistry, const chemical_profile& profile,
                                     cell_slot slot, const intracellular_pool_row& membrane,
                                     reaction_inputs inputs, real dt, real inverse_step,
                                     replication_withdrawals& withdrawals, const chemistry_clock& clock,
                                     chemical_workspace w, reaction_environment environment)
{
    auto& state = chemistry.persistent;
    const auto& repair = profile.forks.recovery;
    if (repair.excised_analog != no_chemical_index)
        chemistry.persistent.fork_recovery.at(slot).residual.refresh(
            chemistry.pool(slot, profile.species_first + profile.replication.nucleotide, membrane),
            chemistry.internal(slot, repair.product_column));
    for (unsigned int s = 0; s < profile.species_count; ++s)
        w.opening[s] = chemistry.pool(slot, profile.species_first + s, membrane);
    if (profile.locus_first != profile.locus_end)
    {
        inputs.chromatin = state.chromatin.row(slot);
        inputs.loci = state.chromatin.parameters();
    }
    inputs.pools = w.opening;
    if (profile.synthesis.memory_min > 0)
        inputs.maintenance_shortfall = state.protein_synthesis.shortfall(slot);
    if (profile.lesion_first != profile.lesion_end)
    {
        inputs.classes = state.lesions.parameters() + profile.lesion_first;
        inputs.damage_by_class = state.lesions.row(slot);
    }
    inputs.lesions = state.dna_damage.enabled() ? state.dna_damage.at(slot).lesions : 0;
    inputs.stress = state.replication.enabled() ? state.replication.at(slot).stress : 0;
    if (profile.forks.enabled())
    {
        inputs.stalled = chemistry.persistent.replication_forks.at(slot).stalled;
        inputs.inherited = chemistry.persistent.replication_forks.at(slot).inherited_loci(profile.forks);
    }
    if (profile.mitosis.enabled() &&
        !advance_spindle(state.mitosis.at(slot), profile.mitosis, inputs, state.reaction_tables.regulators, clock, dt))
        return false;
    if ((profile.reaction_count || profile.synthesis.enabled()) &&
        !react(chemistry, profile, slot, membrane, inputs, dt, inverse_step, w, environment,
               clock.seed, clock.event, clock.id))
        return false;

    replication_increment dna{};
    if (profile.replication.phase != no_chemical_index &&
        !advance_replication(chemistry, profile, slot, membrane, inputs, dt, withdrawals, clock, dna))
        return false;
    advance_chromatin(chemistry, profile, slot, inputs, dna, dt);
    if (profile.apoptosis.enabled() &&
        !advance_apoptosis(state.apoptosis.at(slot), profile.apoptosis, &chemistry.internal(slot, 0),
                           real(1e3) / inputs.inverse_volume, dt, clock))
        return false;
    return advance_repair(chemistry, profile, slot, inputs, dna, dt);
}

struct local_environment
{
    const gpu_cell_location* locations;
    const real* concentrations;
    unsigned int voxels;
    const real* pressure;
    volume_input volumes;
    resident_atp_fluxes atp;
    resident_metabolic_fluxes fluxes;
    resident_footprints footprints;

    KOKKOS_FUNCTION reaction_inputs sample(cell_slot slot, unsigned int phase, real volume) const
    {
        const auto voxel = locations[slot].diffusion_voxel;
        return {nullptr, real(1e3) / volume, voxel >= 0 ? concentrations + voxel : nullptr,
                voxels, pressure ? pressure[slot] : real(0), 0, 0, phase};
    }
};

template<bool large>
void advance_rows(const ExecutionSpace& space, std::size_t work, cell_slot begin, cell_slot rows,
                  resident_chemistry handle, resident_intracellular_pools pools, const resident_cell_state* cells,
                  resident_control* control, bool distributed, local_environment environment, real dt,
                  resident_lineage lineage, double time, unsigned int seed, std::uint64_t event,
                  real* scratch, std::size_t stride)
{
    Kokkos::parallel_for("resident_intracellular_chemistry", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = begin + flat;
        if (slot >= rows || slot >= control->count || control->exhausted)
            return;
        auto chemistry = handle;
        auto& state = chemistry.persistent;
        state.fluxes.clear_rates(slot);
        const auto& cell = cells[slot];
        if (cell.death >= 0 || cell.outside || !(cell.volume.total_volume > 0))
            return;
        const auto& profile = chemistry.profiles()[cell.type];
        if (!profile.species_count)
            return;
        const auto& program = profile.synthesis;
        if (program.enabled() && !cell.active)
            return;
        reaction_environment env{cell.volume.total_volume, 0};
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
        const auto membrane = pools.enabled() ? pools.row(slot) : intracellular_pool_row{nullptr};
        const auto substep = dt / profile.substeps;
        auto inputs = environment.sample(slot, cell.phase, cell.volume.total_volume);
        if (profile.local_volumes)
        {
            const real nuclear = environment.volumes[slot].nuclear;
            if (!(nuclear > 0 && nuclear < cell.volume.total_volume))
            {
                set_bits(&control->exhausted, invalid_chemistry_amount, distributed);
                return;
            }
            inputs.nuclear_scale = real(1e3) / nuclear;
            inputs.cytoplasmic_scale = real(1e3) / (cell.volume.total_volume - nuclear);
        }
        if (lineage.enabled())
            inputs.generation = lineage.generation(slot);
        inputs.traction = environment.footprints.traction(slot);
        inputs.membrane_contacts = state.membrane_contacts.enabled() ? state.membrane_contacts.at(slot) : 0;
        inputs.quiescent = state.checkpoints.enabled() && state.checkpoints.at(slot).quiescent;
        auto* residual = !profile.forks.enabled() &&
                               profile.replication.target > 0 && cell.phase == profile.replication.phase ?
                               state.replication.error(slot) : nullptr;
        replication_withdrawals withdrawals{residual ? *residual : replication_roundoff{}};
        if (profile.forks.nucleotide_count)
        {
            withdrawals.additional = {state.reaction_tables.terms + profile.forks.nucleotide_first,
                                      &chemistry.internal(slot, 0), workspace.additional,
                                      profile.forks.nucleotide_count, profile.replication.target};
        }
        for (unsigned int i = 0; i < profile.substeps; ++i)
        {
            const chemistry_clock clock{lineage, time + double(i) * substep, cell.id, seed, event * profile.substeps + i};
            if (!advance_substep(chemistry, profile, slot, membrane, inputs, substep, real(1) / dt, withdrawals, clock, workspace, env))
            {
                set_bits(&control->exhausted, invalid_chemistry_amount, distributed);
                return;
            }
        }
        if (residual) *residual = withdrawals;
    });
}
}

void advance_intracellular_chemistry(transported_population step, double time)
{
    auto& p = step.population;
    const real dt = step.dt;
    const auto view = p.view;
    if (!view.chemistry)
        return;
    const auto rows = static_cast<std::size_t>(p.execution.work_rows);
    const auto stride = p.chemistry_workspace.width();
    const auto batch = p.chemistry_workspace.batch(rows);
    const local_environment environment{view.kinematics.locations(), p.execution.field.concentrations.data(), p.execution.field.p.nv,
                                        view.kinematics.pressure_values(), view.volume.layout(), view.atp_rates, view.metabolism, view.footprints};
    for (std::size_t base = 0; base < rows; base += batch)
    {
        const auto count = std::min(rows - base, batch);
        p.execution.field.devices.dispatch(p.execution.cell_scope, resident_blocks(count),
            [&](const ExecutionSpace& space, auto first, auto blocks) {
                const auto offset = static_cast<std::size_t>(first) * resident_block;
                const auto work = std::min(count - offset, static_cast<std::size_t>(blocks) * resident_block);
                const auto launch = [&]<bool large>() {
                    auto* scratch = large ? p.chemistry_workspace.row(offset) : nullptr;
                    advance_rows<large>(space, work, base + offset, base + count, view.chemistry,
                                        view.intracellular, view.cells.data(), view.runtime.control, view.runtime.distributed,
                                        environment, dt, view.lineage, time, view.runtime.seed, p.clocks.diffusion_epoch, scratch, stride);
                };
                if (stride)
                    launch.template operator()<true>();
                else
                    launch.template operator()<false>();
            });
    }
}
}
