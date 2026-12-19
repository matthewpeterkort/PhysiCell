#pragma once

#include "phase_scratch.h"
#include "simulation/field/exchange.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
// Dense indices store offsets. On sparse grids only the first row with
// a given key owns that voxel, and the next different key ends its run.
template<bool sorted_keys>
struct exchange_voxel
{
    unsigned int voxel;
    cell_slot first, limit;

    KOKKOS_FUNCTION bool contains(cell_slot index, const cell_slot* ranges) const
    {
        return index < limit && (!sorted_keys || ranges[index] == voxel);
    }

    static KOKKOS_FUNCTION exchange_voxel locate(std::uint64_t row, const cell_slot* ranges,
                                               cell_slot count, unsigned int voxels)
    {
        if constexpr (sorted_keys)
        {
            if (row >= count || ranges[row] >= voxels || (row && ranges[row - 1] == ranges[row]))
                return {};
            return {static_cast<unsigned int>(ranges[row]), static_cast<cell_slot>(row), count};
        }
        if (row >= voxels)
            return {};
        return {static_cast<unsigned int>(row), ranges[row], ranges[row + 1]};
    }
};

static void gather_secretion(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                             resident_view view, const cell_slot* slots, secretion_input* inputs)
{
    Kokkos::parallel_for("gather_secretion", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_rank = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_rank < view.control->count)
        {
            const auto rank = static_cast<cell_slot>(thread_rank);
            inputs[rank] = secretion_state(view.cells[slots[rank]]);
        }
    });
}

// Supply the same rounded reciprocal to both voxel layouts. Device compilers
// can otherwise lower division differently in sparse and dense loops.
struct exchange_voxel_volume
{
    real value;
    real inverse = real(1) / value;
};

template <bool sorted_keys, bool extended_exchange>
static void resident_secretion(const ExecutionSpace& space, std::size_t work_items, unsigned int first_block,
                               resident_view view, const cell_slot* ranges, const cell_slot* slots,
                               const secretion_input* inputs, real* density, unsigned int voxels, real dt,
                               exchange_voxel_volume volume)
{
    Kokkos::parallel_for("resident_secretion", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread = static_cast<std::uint64_t>(first_block) * resident_block + static_cast<std::uint64_t>(flat);
        const auto bin = exchange_voxel<sorted_keys>::locate(
            thread / view.substrates_count, ranges, view.control->count, voxels);
        if (bin.first == bin.limit)
            return;
        const auto substrate = static_cast<unsigned int>(thread % view.substrates_count);
        auto& destination = density[static_cast<std::size_t>(substrate) * voxels + bin.voxel];
        real value = destination;
        for (auto index = bin.first; bin.contains(index, ranges); ++index)
        {
            const auto slot = slots[index];
            const auto cell = inputs ? inputs[index] : secretion_state(view.cells[slot]);
            const auto* column = view.rates[substrate];
            const auto secretion = column ? column[slot] :
                cell.live_exchange ? view.types[cell.type].secretion[substrate] : real(0);
            const auto weight = dt * cell.volume * volume.inverse;
            if constexpr (!extended_exchange)
            {
                const auto& rates = view.substrates[cell.type * view.substrates_count + substrate];
                const auto source = ((real(0) + secretion) * rates.saturation) * weight;
                const auto uptake = cell.live_exchange ? rates.uptake : rates.uptake * real(0.10);
                const auto exported = cell.live_exchange ?
                    (rates.export_rate * dt) * volume.inverse : real(0);
                value = implicit_exchange(value, source, weight * secretion, weight * uptake) + exported;
            }
            else
            {
                const auto profile = view.substrate_profiles ? view.substrate_profiles[slot] : 0;
                const auto rates_row = profile ? profile - 1 : cell.type;
                auto rates = view.substrates[static_cast<std::size_t>(rates_row) * view.substrates_count + substrate];
                if (!cell.live_exchange)
                {
                    rates.uptake *= real(0.10);
                    rates.export_rate = 0;
                }
                if (view.rule_program.changes_exchange_parameters)
                {
                    const auto& cache = view.rule_program.rates;
                    const auto* values = view.rule_state.rates_at(slot);
                    rates.uptake = cache.resolve(cell.type, {resident_behavior::uptake, substrate}, values, rates.uptake);
                    rates.saturation = cache.resolve(cell.type, {resident_behavior::secretion_target, substrate}, values, rates.saturation);
                    rates.export_rate = cache.resolve(cell.type, {resident_behavior::export_rate, substrate}, values, rates.export_rate);
                }
                const auto source = ((real(0) + secretion) * rates.saturation) * weight;
                const auto exported = (rates.export_rate * dt) * volume.inverse;
                const auto next = implicit_exchange(value, source, weight * secretion, weight * rates.uptake) + exported;
                if (view.internalized_substrates)
                    view.internalized_at(slot)[substrate] += (value - next) * volume.value;
                value = next;
            }
        }
        destination = value;
    });
}

template<bool sorted_keys>
static void resident_metabolism(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                gpu_resident_cells& p, real dt)
{
    auto& field = p.field;
    const auto voxels = field.p.nv;
    const auto* ranges = p.diffusion_index.ranges;
    const auto* slots = p.diffusion_index.sorted_slots;
    const auto* cells = p.view.cells;
    const auto* control = p.view.control;
    const auto fluxes = p.view.metabolism;
    const auto* memory = p.view.hypoxia_memory;
    const auto substrates = p.view.substrates_count;
    auto* internalized = p.view.internalized_substrates;
    const auto volume = p.voxel_volume;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    std::size_t product_offset = 0;
    for (unsigned int column = 0; column < fluxes.width; ++column)
    {
        const auto nutrient = p.metabolic_columns[column];
        auto* density = field.concentrations.data() + static_cast<std::size_t>(nutrient.substrate) * voxels;
        const auto scale = dt * nutrient.concentration_per_fmol;
        // All uptake kernels run first. Products become available for uptake on the next step.
        if (nutrient.direction == metabolic_direction::release)
        {
            const auto* yields = p.metabolic_yields.data() + product_offset;
            product_offset += p.types_count;
            Kokkos::parallel_for("metabolic_release", RowRange(space, 0, work_items),
                KOKKOS_LAMBDA(std::size_t flat) {
                    const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
                    if (bin.first == bin.limit)
                        return;
                    real total = 0;
                    for (auto i = bin.first; bin.contains(i, ranges); ++i)
                    {
                        const auto slot = slots[i];
                        const auto product = yields[cells[slot].type];
                        const auto uptake = fluxes.at(slot, product.glucose_column);
                        const auto rate = product.release(uptake, memory ? memory[slot] : real(0));
                        fluxes.at(slot, column) = rate;
                        total += rate;
                        if (internalized)
                            internalized[static_cast<std::size_t>(slot) * substrates + nutrient.substrate] -=
                                rate * scale * volume;
                    }
                    density[bin.voxel] += total * scale;
                });
            continue;
        }
        const auto* kinetics = p.metabolic_kinetics.data() + static_cast<std::size_t>(column) * p.types_count;
        Kokkos::parallel_for("metabolic_uptake", RowRange(space, 0, work_items),
            KOKKOS_LAMBDA(std::size_t flat) {
                const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
                if (bin.first == bin.limit)
                    return;
                const auto concentration = density[bin.voxel];
                real total = 0;
                for (auto i = bin.first; bin.contains(i, ranges); ++i)
                {
                    const auto slot = slots[i];
                    const auto& cell = cells[slot];
                    const auto rate = cell.death < 0
                        ? kinetics[cell.type].demand(concentration, memory ? memory[slot] : real(0)) : real(0);
                    fluxes.at(slot, column) = rate;
                    total += rate;
                }
                const auto balance = consume_nutrient(concentration, total, scale);
                density[bin.voxel] = balance.remaining;
                if (balance.fraction == real(1) && !internalized)
                    return;
                for (auto i = bin.first; bin.contains(i, ranges); ++i)
                {
                    const auto slot = slots[i];
                    auto& rate = fluxes.at(slot, column);
                    rate *= balance.fraction;
                    if (internalized)
                        internalized[static_cast<std::size_t>(slot) * substrates + nutrient.substrate] +=
                            rate * scale * volume;
                }
            });
    }
}

template <bool sorted_keys> static void enqueue_secretion(gpu_resident_cells& p, real dt, const secretion_input* inputs)
{
    const auto& index = p.diffusion_index;
    auto& field = p.field;
    const exchange_voxel_volume volume{p.voxel_volume};
    const auto rows = sorted_keys ? static_cast<std::size_t>(p.work_rows) :
        static_cast<std::size_t>(field.p.nv);
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows * field.p.ns),
                           [&](const ExecutionSpace& space, auto first, auto blocks)
                           {
                               const auto launch = [&]<bool extended_exchange>() {
                                   resident_secretion<sorted_keys, extended_exchange>(
                                       space, static_cast<std::size_t>(blocks) * resident_block,
                                       first, p.view, index.ranges, index.sorted_slots, inputs,
                                       field.concentrations.data(), field.p.nv, dt, volume);
                               };
                               if (p.view.substrate_profiles || p.view.internalized_substrates ||
                                   p.view.rule_program.changes_exchange_parameters)
                                   launch.template operator()<true>();
                               else
                                   launch.template operator()<false>();
                           });
}
} // namespace BioFVM
