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

struct membrane_flux_eval
{
    real x, flux, consumed, slope;
};

static KOKKOS_FUNCTION membrane_flux_eval membrane_exchange_step(
    real amount, real volume, real inward, real outward, real vmax, real km, real dt, real external)
{
    const real cap = volume * real(1e-3);
    const real surface = pow(volume, real(2.0 / 3.0));
    const real g_in = inward * surface * real(1e-3);
    const real g_out = outward * surface * real(1e-3);
    const real R = amount + dt * g_in * external;
    if (R > 0)
    {
        const real aq = cap + dt * g_out;
        const real bq = aq * km + dt * vmax - R;
        const real disc = bq * bq + real(4) * aq * R * km;
        const real root = sqrt(disc);
        // Use the equivalent positive root that adds like-signed terms.
        // For a concentrated pool bq is negative and bq + root loses precision.
        const real x = bq < 0 ? (root - bq) / (real(2) * aq) :
            (real(2) * R * km) / (bq + root);
        const real consumed = vmax * x / (km + x);
        const real curvature = dt * vmax * km / ((km + x) * (km + x));
        const real denominator_x = cap + dt * g_out + curvature;
        return {x, g_in * external - g_out * x, consumed, g_in * (cap + curvature) / denominator_x};
    }
    const real consumed = 0;
    const real curvature = dt * vmax * km / (km * km);
    const real denominator_x = cap + dt * g_out + curvature;
    return {0, g_in * external, consumed, g_in * (cap + curvature) / denominator_x};
}

static KOKKOS_FUNCTION membrane_flux_eval direct_uptake_step(real vmax, real km, real external)
{
    const real c = external > 0 ? external : real(0);
    const real consumed = vmax * c / (km + c);
    return {c, consumed, consumed, vmax * km / ((km + c) * (km + c))};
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
    const auto* membrane = p.view.membrane;
    const auto substrates = p.view.substrates_count;
    auto* internalized = p.view.internalized_substrates;
    auto* intracellular = p.view.intracellular_substrates;
    const auto* all_kinetics = p.metabolic_kinetics.data();
    const auto types_count = p.types_count;
    const auto volume = p.voxel_volume;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    std::size_t product_offset = 0;
    for (unsigned int column = 0; column < fluxes.width; ++column)
    {
        const auto nutrient = p.metabolic_columns[column];
        auto* density = field.concentrations.data() + static_cast<std::size_t>(nutrient.substrate) * voxels;
        const auto scale = dt * nutrient.concentration_per_fmol;
        // All uptake kernels run first. Products become available for uptake on the next step.
        if (nutrient.direction == metabolic_direction::consumption)
            continue;
        if (nutrient.direction == metabolic_direction::release)
        {
            const auto* yields = p.metabolic_yields.data() + product_offset;
            product_offset += types_count;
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
                        const auto uptake = fluxes.at(slot, product.source_column);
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
        const auto* kinetics = all_kinetics + static_cast<std::size_t>(column) * types_count;
        if (nutrient.paired_column != no_metabolic_column)
        {
            const auto paired = nutrient.paired_column;
            const auto substrate = nutrient.substrate;
            const auto per_fmol = nutrient.concentration_per_fmol;
            Kokkos::parallel_for("metabolic_membrane", RowRange(space, 0, work_items),
                KOKKOS_LAMBDA(std::size_t flat) {
                    const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
                    if (bin.first == bin.limit)
                        return;
                    const auto external = density[bin.voxel];
                    real internal_equiv = 0;
                    if (intracellular)
                        for (auto i = bin.first; bin.contains(i, ranges); ++i)
                        {
                            const auto slot = slots[i];
                            const auto& cell = cells[slot];
                            if (cell.death >= 0 || cell.total_volume <= 0)
                                continue;
                            const auto* m = membrane + static_cast<std::size_t>(cell.type) * substrates + substrate;
                            if (m->inward > 0)
                                internal_equiv += fmax(real(0), intracellular[static_cast<std::size_t>(slot) * substrates + substrate]) * per_fmol;
                        }
                    const real high_initial = external + internal_equiv;
                    real low = 0;
                    real high = high_initial;
                    real guess = external;
                    if (high > 0)
                    {
                        for (int iteration = 0; iteration < 32; ++iteration)
                        {
                            real total_flux = 0, total_slope = 0;
                            for (auto i = bin.first; bin.contains(i, ranges); ++i)
                            {
                                const auto slot = slots[i];
                                const auto& cell = cells[slot];
                                if (cell.death >= 0 || cell.total_volume <= 0)
                                    continue;
                                const auto& k = kinetics[cell.type];
                                const auto memory_value = memory ? memory[slot] : real(0);
                                const auto vmax = k.max_rate + memory_value * (k.hypoxic_max_rate - k.max_rate);
                                if (!(vmax > 0))
                                    continue;
                                const auto* m = membrane + static_cast<std::size_t>(cell.type) * substrates + substrate;
                                if (m->inward > 0 && intracellular)
                                {
                                    const auto amount = fmax(real(0), intracellular[static_cast<std::size_t>(slot) * substrates + substrate]);
                                    const auto ev = membrane_exchange_step(amount, cell.total_volume, m->inward, m->outward,
                                        vmax, k.half_saturation, dt, guess);
                                    total_flux += ev.flux;
                                    total_slope += ev.slope;
                                }
                                else
                                {
                                    const auto ev = direct_uptake_step(vmax, k.half_saturation, guess);
                                    total_flux += ev.flux;
                                    total_slope += ev.slope;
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
                    density[bin.voxel] = guess;
                    for (auto i = bin.first; bin.contains(i, ranges); ++i)
                    {
                        const auto slot = slots[i];
                        const auto& cell = cells[slot];
                        const auto& k = kinetics[cell.type];
                        const auto memory_value = memory ? memory[slot] : real(0);
                        const auto vmax = k.max_rate + memory_value * (k.hypoxic_max_rate - k.max_rate);
                        if (cell.death >= 0 || cell.total_volume <= 0 || !(vmax > 0))
                        {
                            fluxes.at(slot, column) = 0;
                            fluxes.at(slot, paired) = 0;
                            continue;
                        }
                        const auto* m = membrane + static_cast<std::size_t>(cell.type) * substrates + substrate;
                        membrane_flux_eval ev;
                        if (m->inward > 0 && intracellular)
                        {
                            const auto amount = fmax(real(0), intracellular[static_cast<std::size_t>(slot) * substrates + substrate]);
                            ev = membrane_exchange_step(amount, cell.total_volume, m->inward, m->outward,
                                vmax, k.half_saturation, dt, guess);
                            intracellular[static_cast<std::size_t>(slot) * substrates + substrate] =
                                ev.x * cell.total_volume * real(1e-3);
                        }
                        else
                            ev = direct_uptake_step(vmax, k.half_saturation, guess);
                        fluxes.at(slot, column) = ev.flux;
                        fluxes.at(slot, paired) = ev.consumed;
                        if (internalized)
                            internalized[static_cast<std::size_t>(slot) * substrates + substrate] +=
                                ev.flux * scale * volume;
                    }
                });
            continue;
        }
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

template <bool sorted_keys>
static void resident_lysis_release(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                   gpu_resident_cells& p, bool removal_only = false)
{
    if (!p.membrane_lysis_release)
        return;
    auto& field = p.field;
    const auto voxels = field.p.nv;
    const auto* ranges = p.diffusion_index.ranges;
    const auto* slots = p.diffusion_index.sorted_slots;
    const auto* cells = p.view.cells;
    const auto* control = p.view.control;
    const auto* phases = p.view.phases;
    const auto* membrane = p.view.membrane;
    auto* intracellular = p.view.intracellular_substrates;
    const auto substrates = p.view.substrates_count;
    if (!intracellular || !membrane)
        return;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    for (const auto& column : p.metabolic_columns)
    {
        if (column.direction != metabolic_direction::consumption)
            continue;
        const auto substrate = column.substrate;
        const auto per_fmol = column.concentration_per_fmol;
        auto* density = field.concentrations.data() + static_cast<std::size_t>(substrate) * voxels;
        Kokkos::parallel_for("metabolic_lysis_release", RowRange(space, 0, work_items),
            KOKKOS_LAMBDA(std::size_t flat) {
                const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
                if (bin.first == bin.limit)
                    return;
                real released = 0;
                for (auto i = bin.first; bin.contains(i, ranges); ++i)
                {
                    const auto slot = slots[i];
                    const auto& cell = cells[slot];
                    const bool triggered = removal_only ? cell.remove :
                        (cell.death >= 0 && phases[cell.phase].entry == resident_entry::lysis);
                    if (!triggered)
                        continue;
                    const auto* parameters = membrane + static_cast<std::size_t>(cell.type) * substrates + substrate;
                    if (!(parameters->release > 0))
                        continue;
                    const auto amount = fmax(real(0), intracellular[static_cast<std::size_t>(slot) * substrates + substrate]);
                    if (!(amount > 0))
                        continue;
                    released += amount * parameters->release;
                    intracellular[static_cast<std::size_t>(slot) * substrates + substrate] = 0;
                }
                density[bin.voxel] += released * per_fmol;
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
