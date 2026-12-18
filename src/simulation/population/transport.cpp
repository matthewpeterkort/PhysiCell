#include "phases.h"
#include "field_exchange.h"
#include "simulation/spatial/spatial_index.h"

namespace BioFVM
{
void advance_transport(gpu_resident_cells& p, real diffusion_dt, bool reuse_inputs)
{
    auto& field = p.field;
    enqueue_LOD(&field, fixed_face_finalization::after_exchange);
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
        enqueue_secretion<true>(p, diffusion_dt, inputs);
    else
        enqueue_secretion<false>(p, diffusion_dt, inputs);
    enqueue_fixed_field_faces(field);
}
} // namespace BioFVM
