#include "simulation/cell/metabolism/carbon.h"
#include "simulation/cell/metabolism/uptake.h"
#include "simulation/population/transport/membrane/hybrid.h"
#include "simulation/population/transport/membrane/support.h"
#include "simulation/cell/metabolism/oxidation.h"
#include "simulation/population/phases.h"
#include "simulation/population/state.h"
#include "simulation/population/transport/supply/voxel_runs.h"

#include <cstddef>
#include <cstdint>

namespace BioFVM
{
PC_HOST_DEVICE inline void resident_carbon_entry_view::apply(unsigned int type, intracellular_pool_row pools, real dt) const
{
    const auto& network = types[type];
    if (!network.active || !(dt > real(0)) || !pools.data())
        return;
    for (unsigned int i = 0; i < network.count; ++i)
        (void)carbon_entry_reaction_step(reactions[network.first + i], terms, pools.data(), dt);
}

PC_HOST_DEVICE inline void resident_oxidation_view::commit(cell_slot slot, unsigned int type,
                           const oxidation_step_values& values, metabolic_fluxes fluxes) const
{
    const auto& pathway = parameters[type];
    fluxes.at(slot, pathway.consumption_column) = values.oxidation_rate;
    fluxes.at(slot, pathway.release_column) = values.product_release_rate;
}

namespace
{
template<bool sorted_keys>
static void resident_metabolism(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                gpu_resident_cells& p, real dt, bool skip_uptake = false)
{
    auto& field = p.field;
    const auto voxels = field.p.nv;
    const auto* ranges = p.diffusion_index.ranges;
    const auto* slots = p.diffusion_index.sorted_slots;
    const auto* cells = p.view.cells;
    const auto* control = p.view.control;
    const auto fluxes = p.view.metabolism;
    const auto hypoxia = p.view.hypoxia;
    const auto pools = p.view.intracellular;
    const auto substrates = p.view.substrates_count;
    auto* internalized = p.view.internalized_substrates;
    const auto* all_kinetics = p.metabolic_kinetics.data();
    const auto types_count = p.types_count;
    const auto volume = field.liquid.voxel_volume(p.voxel_volume);
    const auto section = field.mesh.section();
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    std::size_t product_offset = 0;
    for (unsigned int column = 0; column < fluxes.width; ++column)
    {
        const auto nutrient = p.metabolic_columns[column];
        auto* density = field.concentrations.data() + static_cast<std::size_t>(nutrient.substrate) * voxels;
        const auto per_fmol = nutrient.concentration_per_fmol * field.liquid.inverse_capacity_ratio();
        const auto scale = dt * per_fmol;
        // All uptake kernels run first. Products become available for uptake on the next step.
        if (nutrient.direction == metabolic_direction::consumption)
            continue;
        if (skip_uptake && nutrient.direction == metabolic_direction::uptake)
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
                        const auto rate = product.release(uptake, hypoxia.value(slot));
                        fluxes.at(slot, column) = rate;
                        total += rate;
                        if (internalized)
                            internalized[static_cast<std::size_t>(slot) * substrates + nutrient.substrate] -=
                                rate * scale * volume;
                    }
                    density[bin.voxel] += total * scale * section.inverse_scale(bin.voxel);
                });
            continue;
        }
        const auto* kinetics = all_kinetics + static_cast<std::size_t>(column) * types_count;
        if (nutrient.paired_column != no_metabolic_column)
        {
            const auto paired = nutrient.paired_column;
            const auto substrate = nutrient.substrate;
            const hybrid_metabolism_workspace hybrid{
                p.hybrid_group_rows.data(), p.hybrid_group_x.data(),
                p.hybrid_group_slope.data(),
                p.report_shared_counters ? p.hybrid_metabolism_stats.data() : nullptr};
            const auto* types = p.view.types;
            const auto* concentrations = field.concentrations.data();
            Kokkos::parallel_for("metabolic_membrane", RowRange(space, 0, work_items),
                KOKKOS_LAMBDA(std::size_t flat) {
                    const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
                    if (bin.first == bin.limit)
                        return;
                    auto run_end = bin.limit;
                    if constexpr (sorted_keys)
                    {
                        run_end = bin.first;
                        while (run_end < bin.limit && ranges[run_end] == bin.voxel)
                            ++run_end;
                    }
                    hybrid_membrane_solver solver(
                        cells, types, slots, kinetics, hypoxia, pools, fluxes, hybrid, column, paired,
                        substrate, dt, per_fmol * section.inverse_scale(bin.voxel), scale * section.inverse_scale(bin.voxel),
                        volume * section.volume_scale(bin.voxel), internalized, substrates, bin.first, run_end);
                    solver.voxel_fields = concentrations + bin.voxel;
                    solver.voxel_stride = voxels;
                    const auto guess = solver.solve(density[bin.voxel]);
                    solver.apply(guess);
                    density[bin.voxel] = guess;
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
                    const auto rate =
                        cell.death < 0 ? kinetics[cell.type].demand(concentration, hypoxia.value(slot)) : real(0);
                    fluxes.at(slot, column) = rate;
                    total += rate;
                }
                const auto balance = consume_nutrient(concentration, total, scale * section.inverse_scale(bin.voxel));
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
    const auto pools = p.view.intracellular;
    const auto chemistry = p.view.chemistry;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    for (const auto& column : p.metabolic_columns)
    {
        if (column.direction != metabolic_direction::consumption)
            continue;
        const auto substrate = column.substrate;
        const auto section = field.mesh.section();
        const auto per_fmol = column.concentration_per_fmol * field.liquid.inverse_capacity_ratio();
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
                    const auto before = chemistry.removed ? pools.row(slot)[substrate] : real(0);
                    const auto mobilized = pools.release(slot, cell.type, substrate);
                    if (mobilized > 0)
                        chemistry.record_membrane_loss(substrate, before - mobilized);
                    released += mobilized;
                }
                density[bin.voxel] += released * per_fmol * section.inverse_scale(bin.voxel);
            });
    }
}

template <bool sorted_keys>
static void resident_carbon_entry(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                  gpu_resident_cells& p, real dt)
{
    if (!p.view.carbon_entry.enabled())
        return;
    auto& field = p.field;
    const auto voxels = field.p.nv;
    const auto* ranges = p.diffusion_index.ranges;
    const auto* slots = p.diffusion_index.sorted_slots;
    const auto* cells = p.view.cells;
    const auto* control = p.view.control;
    const auto pools = p.view.intracellular;
    const auto carbon_entry = p.view.carbon_entry;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("metabolic_carbon_entry", RowRange(space, 0, work_items),
        KOKKOS_LAMBDA(std::size_t flat) {
            const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
            if (bin.first == bin.limit)
                return;
            for (auto i = bin.first; bin.contains(i, ranges); ++i)
            {
                const auto slot = slots[i];
                const auto& cell = cells[slot];
                if (cell.death >= 0 || cell.outside || !cell.active || !(cell.total_volume > 0))
                    continue;
                if (!carbon_entry.parameter(cell.type).active)
                    continue;
                carbon_entry.apply(cell.type, pools.row(slot), dt);
            }
        });
}

template <bool sorted_keys>
static void resident_oxidation(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                               gpu_resident_cells& p, real dt)
{
    if (!p.view.oxidation.enabled())
        return;
    auto& field = p.field;
    const auto voxels = field.p.nv;
    auto* concentrations = field.concentrations.data();
    const auto* ranges = p.diffusion_index.ranges;
    const auto* slots = p.diffusion_index.sorted_slots;
    const auto* cells = p.view.cells;
    const auto* control = p.view.control;
    const auto pools = p.view.intracellular;
    const auto oxidation = p.view.oxidation;
    const auto section = field.mesh.section();
    const auto fill_scale = field.liquid.inverse_capacity_ratio();
    const auto fluxes = p.view.metabolism;
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("metabolic_oxidation", RowRange(space, 0, work_items),
        KOKKOS_LAMBDA(std::size_t flat) {
            const auto bin = exchange_voxel<sorted_keys>::locate(offset + flat, ranges, control->count, voxels);
            if (bin.first == bin.limit)
                return;
            for (auto i = bin.first; bin.contains(i, ranges); ++i)
            {
                const auto slot = slots[i];
                const auto& cell = cells[slot];
                if (cell.death >= 0 || cell.outside || !cell.active || !(cell.total_volume > 0))
                    continue;
                const auto& pathway = oxidation.parameter(cell.type);
                if (!pathway.active)
                    continue;
                auto* oxygen_density = concentrations +
                    static_cast<std::size_t>(pathway.oxygen) * voxels;
                auto* product_density = concentrations +
                    static_cast<std::size_t>(pathway.product) * voxels;
                const auto oxygen_mM = oxygen_density[bin.voxel];
                const auto inverse_capacity = fill_scale * section.inverse_scale(bin.voxel);
                const auto oxygen_per_fmol = pathway.oxygen_per_fmol * inverse_capacity;
                const auto oxygen_amount = oxygen_mM > 0 ? oxygen_mM / oxygen_per_fmol : real(0);
                const auto values = allocate_oxidation(
                    pools.available(slot, pathway.substrate), cell.total_volume,
                    pathway.max_rate, pathway.half_saturation, oxygen_amount,
                    pathway.oxygen_per_substrate, pathway.product_per_substrate, dt);
                if (values.remaining_oxygen_amount != oxygen_amount)
                    oxygen_density[bin.voxel] = values.remaining_oxygen_amount * oxygen_per_fmol;
                if (values.product_amount > 0)
                    product_density[bin.voxel] += values.product_amount * (pathway.product_per_fmol * inverse_capacity);
                if (values.oxidation_rate > 0)
                    pools.row(slot).at(pathway.substrate) = values.remaining_internal_amount;
                oxidation.commit(slot, cell.type, values, fluxes);
            }
        });
}

template<bool sorted_keys>
static void enqueue_metabolic_exchange(gpu_resident_cells& p, real dt)
{
    auto& field = p.field;
    const auto rows = sorted_keys ? static_cast<std::size_t>(p.work_rows) : static_cast<std::size_t>(field.p.nv);
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows), [&](const ExecutionSpace& space, auto first, auto count) {
        const auto work = static_cast<std::size_t>(count) * resident_block;
        resident_metabolism<sorted_keys>(space, work, first, p, dt, p.support_footprint);
        resident_lysis_release<sorted_keys>(space, work, first, p);
        resident_carbon_entry<sorted_keys>(space, work, first, p, dt);
        resident_oxidation<sorted_keys>(space, work, first, p, dt);
    });
}
}

void exchange_metabolites(gpu_resident_cells& p, real dt)
{
    if (p.metabolic_columns.empty())
        return;
    if (p.support_footprint)
        resident_support_exchange(p, dt);
    if (p.diffusion_index.layout == bin_layout::sorted_keys)
        enqueue_metabolic_exchange<true>(p, dt);
    else
        enqueue_metabolic_exchange<false>(p, dt);
}

void release_removed_cell_metabolites(gpu_resident_cells& p)
{
    if (!p.membrane_lysis_release)
        return;
    if (!p.diffusion_index.ranges || !p.diffusion_index.sorted_slots)
        return;
    auto& field = p.field;
    const auto rows = static_cast<std::size_t>(p.work_rows);
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows), [&](const ExecutionSpace& space, auto first, auto count) {
        const auto work = static_cast<std::size_t>(count) * resident_block;
        if (p.diffusion_index.layout == bin_layout::sorted_keys)
            resident_lysis_release<true>(space, work, first, p, true);
        else
            resident_lysis_release<false>(space, work, first, p, true);
    });
}
} // namespace BioFVM
