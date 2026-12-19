#include "phases.h"
#include "field_exchange.h"
#include "simulation/spatial/bin_membership.h"
#include "simulation/spatial/spatial_index.h"

namespace BioFVM
{
static void resident_pack_diffusion_keys(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                         resident_view view, unsigned int voxels, cell_slot* keys, cell_slot* slots)
{
    Kokkos::parallel_for("resident_pack_diffusion_keys", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_row = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_row >= view.capacity)
            return;
        const auto row = static_cast<cell_slot>(thread_row);
        const auto voxel = row < view.control->count ? resident_secretion_voxel(view, row) : -1;
        // Cells outside the grid skip all exchange kernels this step. Keep
        // the preceding measurement until transport actually advances.
        if (voxel < 0 && row < view.control->count)
            view.metabolism.clear(row);
        keys[row] = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
        if (slots)
            slots[row] = row;
    });
}

template<bool sorted_keys>
static void exchange_substrates(gpu_resident_cells& p, real dt, const secretion_input* inputs)
{
    enqueue_secretion<sorted_keys>(p, dt, inputs);
    if (p.metabolic_columns.empty())
        return;
    auto& field = p.field;
    const auto rows = sorted_keys ? static_cast<std::size_t>(p.work_rows) : static_cast<std::size_t>(field.p.nv);
    const auto scope = p.partitions.active(p.work_rows) ? device_scope::all : field.transport;
    field.devices.dispatch(scope, resident_blocks(rows), [&](const ExecutionSpace& space, auto first, auto count) {
        resident_metabolism<sorted_keys>(space, static_cast<std::size_t>(count) * resident_block, first, p, dt);
        resident_lysis_release<sorted_keys>(space, static_cast<std::size_t>(count) * resident_block, first, p);
    });
}

static void update_hypoxia(const ExecutionSpace& space, std::size_t work, unsigned int first,
                           resident_view view, const real* concentrations, unsigned int voxels, real dt)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("hypoxia_memory", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = offset + row;
        if (slot >= view.control->count)
            return;
        const auto& cell = view.cells[slot];
        const auto voxel = view.locations[slot].diffusion_voxel;
        if (!cell.active || cell.outside || cell.death >= 0 || voxel < 0)
            return;
        const auto response = view.types[cell.type].hypoxia;
        if (response.threshold > 0)
        {
            const auto oxygen = concentrations[static_cast<std::size_t>(response.substrate) * voxels + voxel];
            auto& memory = view.hypoxia_memory[slot];
            memory = response.advance(memory, oxygen, dt);
        }
    });
}

void release_removed_cells(gpu_resident_cells& p)
{
    if (!p.membrane_lysis_release || !p.view.intracellular_substrates)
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

void advance_transport(gpu_resident_cells& p, real diffusion_dt, bool reuse_inputs)
{
    auto& field = p.field;
    enqueue_LOD(&field, fixed_face_finalization::after_exchange);
    enqueue_vessel_exchange(field);
    const auto blocks = resident_blocks(p.work_rows);
    auto& diffusion = p.diffusion_index;
    auto* inputs = transport_secretion_scratch(p);
    if (p.diffusion_index_dirty)
    {
        // Skip a one-use gather if this step will invalidate the index again.
        if (!reuse_inputs && !field.devices.multiple())
            inputs = nullptr;
        field.devices.dispatch(p.cell_scope, blocks,
                               [&](const ExecutionSpace& space, auto first, auto count)
                               {
                                   resident_pack_diffusion_keys(
                                       space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                       field.p.nv, p.moved_slots,
                                       p.partitions.active(p.work_rows) ? nullptr : diffusion.slots.front());
                               });
        resident_build_index(p, diffusion, field.p.nv, blocks);
        if (inputs && !diffusion.staged)
            field.devices.dispatch(p.cell_scope, blocks,
                                   [&](const ExecutionSpace& space, auto first, auto count)
                                   {
                                       gather_secretion(space, static_cast<std::size_t>(count) * resident_block, first,
                                                        p.view, diffusion.sorted_slots, inputs);
                                   });
        p.diffusion_index_dirty = false;
    }
    if (diffusion.layout == bin_layout::sorted_keys)
        exchange_substrates<true>(p, diffusion_dt, inputs);
    else
        exchange_substrates<false>(p, diffusion_dt, inputs);
    enqueue_fixed_field_faces(field);
    if (p.view.hypoxia_memory)
        field.devices.dispatch(p.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
            update_hypoxia(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                           field.concentrations.data(), field.p.nv, diffusion_dt);
        });
}
} // namespace BioFVM
