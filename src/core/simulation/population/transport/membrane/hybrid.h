#pragma once

#include "simulation/cell/metabolism/uptake.h"
#include "simulation/population/phenotype/metabolism/hypoxia.h"
#include "simulation/population/phenotype/metabolism/fluxes.h"
#include "simulation/population/state.h"
#include "simulation/intracellular/state/membrane.h"
#include "simulation/cell/types.h"
#include "simulation/cell/metabolism/oxidation.h"

#include <bit>
#include <cstddef>

namespace BioFVM
{
struct hybrid_metabolism_workspace
{
    cell_slot* group_row{};
    real* shared_x{};
    real* group_slope{};
    hybrid_metabolism_diagnostics* stats{};

    PC_HOST_DEVICE bool enabled() const
    {
        return group_row && shared_x && group_slope;
    }
};

struct hybrid_membrane_solver
{
    static constexpr unsigned int lookup_limit = 16;
    static constexpr cell_slot no_group = ~cell_slot{0};

    const resident_cell_state* cells{};
    const resident_type* types{};
    const cell_slot* slots{};
    const michaelis_menten* kinetics{};
    hypoxia_memory hypoxia{};
    intracellular_pools pools{};
    metabolic_fluxes fluxes{};
    hybrid_metabolism_workspace workspace{};
    unsigned int column{}, paired{}, substrate{};
    real dt{}, per_fmol{}, scale{}, voxel_volume{};
    real* internalized{};
    unsigned int substrates_count{};
    cell_slot first{}, limit{};
    const real* voxel_fields{};
    std::size_t voxel_stride{};

    PC_HOST_DEVICE hybrid_membrane_solver(
        const resident_cell_state* cells_, const resident_type* types_, const cell_slot* slots_,
        const michaelis_menten* kinetics_, hypoxia_memory hypoxia_, intracellular_pools pools_,
        metabolic_fluxes fluxes_, hybrid_metabolism_workspace workspace_, unsigned int column_,
        unsigned int paired_, unsigned int substrate_, real dt_, real per_fmol_, real scale_,
        real voxel_volume_, real* internalized_, unsigned int substrates_count_, cell_slot first_,
        cell_slot limit_)
        : cells(cells_), types(types_), slots(slots_), kinetics(kinetics_), hypoxia(hypoxia_), pools(pools_),
          fluxes(fluxes_), workspace(workspace_), column(column_), paired(paired_), substrate(substrate_),
          dt(dt_), per_fmol(per_fmol_), scale(scale_), voxel_volume(voxel_volume_),
          internalized(internalized_), substrates_count(substrates_count_), first(first_), limit(limit_)
    {
    }

    PC_HOST_DEVICE bool grouped() const
    {
        return workspace.enabled();
    }

    PC_HOST_DEVICE static bool same_bits(real left, real right)
    {
        return Kokkos::bit_cast<real_bits>(left) == Kokkos::bit_cast<real_bits>(right);
    }

    PC_HOST_DEVICE bool valid_cell(cell_slot slot) const
    {
        const auto& cell = cells[slot];
        if (cell.death >= 0 || !(cell.volume.total_volume > 0))
            return false;
        const auto& membrane = pools.membrane(cell.type, substrate);
        const auto memory = hypoxia.value(slot);
        const auto& k = kinetics[cell.type];
        const auto vmax = membrane.storage_only ? real(0) :
            k.max_rate + memory * (k.hypoxic_max_rate - k.max_rate);
        return vmax > 0 || membrane.exchanges();
    }

    PC_HOST_DEVICE bool same_state(cell_slot slot, cell_slot representative) const
    {
        const auto& cell = cells[slot];
        const auto& other = cells[representative];
        if (cell.type != other.type)
            return false;
        if (!same_bits(hypoxia.value(slot), hypoxia.value(representative)))
            return false;
        const auto& membrane = pools.membrane(cell.type, substrate);
        if (membrane.exchanges())
        {
            if (!same_bits(cell.volume.total_volume, other.volume.total_volume))
                return false;
            if (!same_bits(pools.available(slot, substrate), pools.available(representative, substrate)))
                return false;
        }
        return true;
    }

    PC_HOST_DEVICE void build_groups() const
    {
        unsigned long long eligible = 0;
        unsigned long long leaders = 0;
        unsigned long long comparisons = 0;
        for (auto row = first; row < limit; ++row)
        {
            const auto slot = slots[row];
            if (!valid_cell(slot))
            {
                workspace.group_row[row] = no_group;
                continue;
            }
            const auto& cell = cells[slot];
            if (!types[cell.type].share_voxel_response)
            {
                workspace.group_row[row] = row;
                continue;
            }
            ++eligible;
            cell_slot representative = row;
            unsigned int inspected = 0;
            for (auto prior = first; prior < row && inspected < lookup_limit; ++prior)
            {
                ++inspected;
                if (workspace.group_row[prior] != prior)
                    continue;
                const auto& candidate = cells[slots[prior]];
                if (!types[candidate.type].share_voxel_response)
                    continue;
                if (same_state(slot, slots[prior]))
                {
                    representative = prior;
                    break;
                }
            }
            comparisons += inspected;
            workspace.group_row[row] = representative;
            if (representative == row)
                ++leaders;
        }
        if (workspace.stats && eligible)
        {
            Kokkos::atomic_add(&workspace.stats->eligible, eligible);
            Kokkos::atomic_add(&workspace.stats->leaders, leaders);
            Kokkos::atomic_add(&workspace.stats->comparisons, comparisons);
            Kokkos::atomic_add(&workspace.stats->voxel_solves, 1ULL);
        }
    }

    PC_HOST_DEVICE bool evaluate_cell(cell_slot slot, real guess, membrane_flux_eval& ev) const
    {
        const auto& cell = cells[slot];
        if (cell.death >= 0 || !(cell.volume.total_volume > 0))
            return false;
        const auto& k = kinetics[cell.type];
        const auto memory = hypoxia.value(slot);
        const auto& membrane = pools.membrane(cell.type, substrate);
        const auto vmax = membrane.storage_only ? real(0) :
            k.max_rate + memory * (k.hypoxic_max_rate - k.max_rate);
        if (!(vmax > 0) && !(membrane.exchanges()))
            return false;
        if (membrane.carrier_count > 0)
        {
            auto competitor = [&](unsigned int field) { return voxel_fields[voxel_stride * field]; };
            ev = primitives::multi_carrier_exchange_step(pools.available(slot, substrate), cell.volume.total_volume,
                membrane, pools.carriers + membrane.carrier_first, dt, guess, competitor);
        }
        else if (membrane.capacity > 0)
        {
            const real competitor = membrane.competitor_half > 0 ?
                voxel_fields[voxel_stride * membrane.competitor] : real(0);
            ev = carrier_exchange_step(pools.available(slot, substrate), cell.volume.total_volume, membrane,
                                       dt, guess, competitor);
        }
        else if (membrane.exchanges())
            ev = membrane_exchange_step(pools.available(slot, substrate), cell.volume.total_volume, membrane.inward,
                                        membrane.outward, vmax, k.half_saturation, dt, guess);
        else
            ev = direct_uptake_step(vmax, k.half_saturation, guess);
        return true;
    }

    PC_HOST_DEVICE real initial_internal_equiv() const
    {
        real total = 0;
        for (auto row = first; row < limit; ++row)
        {
            const auto slot = slots[row];
            const auto& cell = cells[slot];
            if (cell.death >= 0 || !(cell.volume.total_volume > 0))
                continue;
            const auto& membrane = pools.membrane(cell.type, substrate);
            if (membrane.exchanges())
                total += pools.available(slot, substrate) * per_fmol;
        }
        return total;
    }

    PC_HOST_DEVICE real solve(real external) const
    {
        if (grouped())
            build_groups();
        const auto high_initial = external + initial_internal_equiv();
        real low = 0;
        real high = high_initial;
        real guess = external;
        if (high > 0)
        {
            for (int iteration = 0; iteration < 32; ++iteration)
            {
                real total_flux = 0, total_slope = 0;
                if (!grouped())
                {
                    for (auto row = first; row < limit; ++row)
                    {
                        membrane_flux_eval ev;
                        if (!evaluate_cell(slots[row], guess, ev))
                            continue;
                        total_flux += ev.flux;
                        total_slope += ev.slope;
                    }
                }
                else
                {
                    for (auto row = first; row < limit; ++row)
                    {
                        if (workspace.group_row[row] != row)
                            continue;
                        membrane_flux_eval ev;
                        if (!evaluate_cell(slots[row], guess, ev))
                        {
                            workspace.shared_x[row] = 0;
                            workspace.group_slope[row] = 0;
                            continue;
                        }
                        workspace.shared_x[row] = ev.flux;
                        workspace.group_slope[row] = ev.slope;
                    }
                    for (auto row = first; row < limit; ++row)
                    {
                        const auto rep = workspace.group_row[row];
                        if (rep == no_group)
                            continue;
                        total_flux += workspace.shared_x[rep];
                        total_slope += workspace.group_slope[rep];
                    }
                }
                const auto residual = guess - external + per_fmol * dt * total_flux;
                const auto derivative = 1 + per_fmol * dt * total_slope;
                if (residual > 0)
                    high = guess;
                else
                    low = guess;
                if (residual == 0)
                    break;
                real next = derivative > 0 ? guess - residual / derivative : real(0.5) * (low + high);
                // A rounded Newton step can already be stationary in FP32.
                // Bisecting from there would move away from the solution.
                if (next == guess)
                    break;
                if (!(next > low && next < high))
                    next = 0.5 * (low + high);
                if (fabs(next - guess) <= real(1e-10) * (1 + high))
                {
                    guess = next;
                    break;
                }
                guess = next;
            }
        }
        else
            guess = 0;
        return guess;
    }

    PC_HOST_DEVICE void apply_ungrouped(real guess) const
    {
        for (auto row = first; row < limit; ++row)
        {
            const auto slot = slots[row];
            membrane_flux_eval ev;
            if (!evaluate_cell(slot, guess, ev))
            {
                fluxes.at(slot, column) = 0;
                fluxes.at(slot, paired) = 0;
                continue;
            }
            const auto& cell = cells[slot];
            const auto& membrane = pools.membrane(cell.type, substrate);
            if (membrane.exchanges())
                pools.commit_exchange(slot, substrate, cell.volume.total_volume, ev.x, ev.flux - ev.consumed, dt);
            fluxes.at(slot, column) = ev.flux;
            fluxes.at(slot, paired) = ev.consumed;
            if (internalized)
                internalized[static_cast<std::size_t>(slot) * substrates_count + substrate] +=
                    ev.flux * scale * voxel_volume;
        }
    }

    PC_HOST_DEVICE void apply_grouped(real guess) const
    {
        for (auto row = first; row < limit; ++row)
        {
            if (workspace.group_row[row] != row)
                continue;
            const auto slot = slots[row];
            membrane_flux_eval ev;
            if (!evaluate_cell(slot, guess, ev))
            {
                fluxes.at(slot, column) = 0;
                fluxes.at(slot, paired) = 0;
                workspace.shared_x[row] = 0;
                continue;
            }
            fluxes.at(slot, column) = ev.flux;
            fluxes.at(slot, paired) = ev.consumed;
            workspace.shared_x[row] = ev.x;
        }
        for (auto row = first; row < limit; ++row)
        {
            const auto slot = slots[row];
            const auto representative_row = workspace.group_row[row];
            if (representative_row == no_group)
            {
                fluxes.at(slot, column) = 0;
                fluxes.at(slot, paired) = 0;
                continue;
            }
            const auto source = slots[representative_row];
            const auto flux = fluxes.at(source, column);
            const auto consumed = fluxes.at(source, paired);
            fluxes.at(slot, column) = flux;
            fluxes.at(slot, paired) = consumed;
            const auto& cell = cells[slot];
            const auto& membrane = pools.membrane(cell.type, substrate);
            if (membrane.exchanges())
                pools.commit_exchange(slot, substrate, cell.volume.total_volume,
                                      workspace.shared_x[representative_row], flux - consumed, dt);
            if (internalized)
                internalized[static_cast<std::size_t>(slot) * substrates_count + substrate] +=
                    flux * scale * voxel_volume;
        }
    }

    PC_HOST_DEVICE void apply(real guess) const
    {
        if (grouped())
            apply_grouped(guess);
        else
            apply_ungrouped(guess);
    }
};
}
