#include "simulation/cell/metabolism/volume.h"
#include "simulation/cell/fate/cycle/response.h"
#include "../phases.h"
#include "simulation/population/transport/supply/biosynthesis.h"
#include "simulation/population/transport/supply/buffer.h"
#include "simulation/population/transport/supply/secretion.h"
#include "simulation/spatial/bin_membership.h"
#include "simulation/spatial/spatial_index.h"

namespace BioFVM
{
PC_HOST_DEVICE inline void resident_hypoxia_memory::advance(cell_slot slot, const hypoxia_response& response, real oxygen, real dt) const
{
    values[slot] = response.advance(values[slot], oxygen, dt);
}

static void resident_pack_diffusion_keys(const ExecutionSpace& space, std::size_t work_items, unsigned int first,
                                         resident_view view, unsigned int voxels, cell_slot* keys, cell_slot* slots)
{
    Kokkos::parallel_for("resident_pack_diffusion_keys", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto thread_row = static_cast<std::uint64_t>(first) * resident_block + static_cast<std::uint64_t>(flat);
        if (thread_row >= view.runtime.capacity)
            return;
        const auto row = static_cast<cell_slot>(thread_row);
        const auto voxel = row < view.runtime.control->count ? resident_secretion_voxel(view, row) : -1;
        // Cells outside the grid skip all exchange kernels this step. Keep
        // the preceding measurement until transport actually advances.
        if (voxel < 0 && row < view.runtime.control->count)
        {
            view.metabolism.clear(row);
            view.atp_rates.clear(row);
            view.biosynthesis.clear(row);
        }
        keys[row] = voxel < 0 ? voxels : static_cast<unsigned int>(voxel);
        if (slots)
            slots[row] = row;
    });
}

static void update_hypoxia(const ExecutionSpace& space, std::size_t work, unsigned int first,
                           resident_view view, const real* concentrations, unsigned int voxels, real dt)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("hypoxia_memory", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = offset + row;
        if (slot >= view.runtime.control->count)
            return;
        const auto& cell = view.cells[slot];
        const auto voxel = view.locations[slot].diffusion_voxel;
        if (!cell.active || cell.outside || cell.death >= 0 || voxel < 0)
            return;
        const auto response = view.cycle.types[cell.type].hypoxia;
        if (response.threshold > 0)
        {
            const auto oxygen = concentrations[static_cast<std::size_t>(response.substrate) * voxels + voxel];
            view.hypoxia.advance(slot, response, oxygen, dt);
        }
    });
}

static void update_buffer_ph(const ExecutionSpace& space, std::size_t work, unsigned int first,
                             resident_view view, const real* density, unsigned int voxels)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("buffer_readout", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = offset + row;
        if (slot >= view.runtime.control->count)
            return;
        const auto slot_index = static_cast<cell_slot>(slot);
        view.buffer.update(slot_index, view.cells[slot_index],
                           view.locations[slot_index].diffusion_voxel, density, voxels);
    });
}

template<bool sorted_keys>
static void update_buffer_ph_shared(const ExecutionSpace& space, std::size_t work, unsigned int first,
                                    std::size_t rows, resident_view view, const cell_slot* ranges,
                                    const cell_slot* slots, const real* density, unsigned int voxels,
                                    buffer_shared_diagnostics* diagnostics)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("buffer_readout_shared", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = offset + flat;
        if (row < rows)
            buffer_shared_update<sorted_keys, resident_cell_state>{
                view.buffer, view.cells.data(), view.runtime.control, ranges, slots, density, voxels, diagnostics}(row);
    });
}

static void update_atp(const ExecutionSpace& space, std::size_t work, unsigned int first, resident_view view)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("atp_production", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = offset + row;
        if (slot >= view.runtime.control->count)
            return;
        const auto slot_index = static_cast<cell_slot>(slot);
        view.atp_rates.update(slot_index, view.cells[slot_index], view.metabolism.row(slot_index));
    });
}

static void update_biosynthesis(const ExecutionSpace& space, std::size_t work, unsigned int first,
                                resident_view view)
{
    const auto offset = static_cast<std::uint64_t>(first) * resident_block;
    Kokkos::parallel_for("biosynthesis_allocation", RowRange(space, 0, work), KOKKOS_LAMBDA(std::size_t row) {
        const auto slot = offset + row;
        if (slot >= view.runtime.control->count)
            return;
        const auto slot_index = static_cast<cell_slot>(slot);
        view.biosynthesis.update(slot_index, view.cells[slot_index], view.metabolism.row(slot_index));
    });
}

void advance_transport(gpu_resident_cells& p, real diffusion_dt, bool reuse_inputs)
{
    auto& field = p.execution.field;
    enqueue_LOD(&field, fixed_face_finalization::after_exchange);
    enqueue_vessel_exchange(field);
    const auto react_half = [&] {
        if (field.chemistry.enabled())
            field.chemistry.advance(field.concentrations.data(), field.mesh.section(), field.liquid.capture().volume_ml,
                                    0.5 * diffusion_dt);
    };
    react_half();
    const auto blocks = resident_blocks(p.execution.work_rows);
    auto& diffusion = p.keys.diffusion_index;
    auto* inputs = transport_secretion_scratch(p);
    if (p.keys.diffusion_index_dirty)
    {
        // Skip a one-use gather if this step will invalidate the index again.
        if (!reuse_inputs && !field.devices.multiple())
            inputs = nullptr;
        field.devices.dispatch(p.execution.cell_scope, blocks,
                               [&](const ExecutionSpace& space, auto first, auto count)
                               {
                                   resident_pack_diffusion_keys(
                                       space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                       field.p.nv, p.keys.moved_slots,
                                       p.keys.partitions.active(p.execution.work_rows) ? nullptr : diffusion.slots.front());
                               });
        resident_build_index(p, diffusion, field.p.nv, blocks);
        if (inputs && !diffusion.staged)
            field.devices.dispatch(p.execution.cell_scope, blocks,
                                   [&](const ExecutionSpace& space, auto first, auto count)
                                   {
                                       gather_secretion(space, static_cast<std::size_t>(count) * resident_block, first,
                                                        p.view, diffusion.sorted_slots, inputs);
                                   });
        p.keys.diffusion_index_dirty = false;
    }
    if (diffusion.layout == bin_layout::sorted_keys)
        enqueue_secretion<true>(p, diffusion_dt, inputs);
    else
        enqueue_secretion<false>(p, diffusion_dt, inputs);
    exchange_metabolites(p, diffusion_dt);
    react_half();
    enqueue_fixed_field_faces(field);
    if (p.view.atp_rates.enabled())
        field.devices.dispatch(p.execution.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
            update_atp(space, static_cast<std::size_t>(count) * resident_block, first, p.view);
        });
    if (p.view.biosynthesis.enabled())
        field.devices.dispatch(p.execution.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
            update_biosynthesis(space, static_cast<std::size_t>(count) * resident_block, first, p.view);
        });
    if (p.view.buffer.enabled())
    {
        if (p.execution.field.buffer.share_voxel_response)
        {
            auto* diagnostics = p.diagnostics.buffer_counters();
            const auto& index = p.keys.diffusion_index;
            const bool sorted = index.layout == bin_layout::sorted_keys;
            const auto rows = static_cast<std::size_t>(sorted ? p.execution.work_rows : field.p.nv + 1);
            const auto shared_blocks = resident_blocks(rows);
            const auto scope = p.keys.partitions.active(p.execution.work_rows) ? device_scope::all : field.transport;
            if (sorted)
                field.devices.dispatch(scope, shared_blocks,
                    [&](const ExecutionSpace& space, auto first, auto count) {
                        update_buffer_ph_shared<true>(space, static_cast<std::size_t>(count) * resident_block,
                            first, rows, p.view, index.ranges, index.sorted_slots, field.concentrations.data(),
                            field.p.nv, diagnostics);
                    });
            else
                field.devices.dispatch(scope, shared_blocks,
                    [&](const ExecutionSpace& space, auto first, auto count) {
                        update_buffer_ph_shared<false>(space, static_cast<std::size_t>(count) * resident_block,
                            first, rows, p.view, index.ranges, index.sorted_slots, field.concentrations.data(),
                            field.p.nv, diagnostics);
                    });
        }
        else
        {
            field.devices.dispatch(p.execution.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
                update_buffer_ph(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                                 field.concentrations.data(), field.p.nv);
            });
        }
    }
    if (p.view.hypoxia)
        field.devices.dispatch(p.execution.cell_scope, blocks, [&](const ExecutionSpace& space, auto first, auto count) {
            update_hypoxia(space, static_cast<std::size_t>(count) * resident_block, first, p.view,
                           field.concentrations.data(), field.p.nv, diffusion_dt);
        });
}
} // namespace BioFVM
