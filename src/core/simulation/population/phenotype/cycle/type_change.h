#pragma once

#include "simulation/population/storage/columns.h"

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_change_type(const resident_view& view, cell_slot slot, unsigned int index)
{
    auto& cell = view.cells[slot];
    const auto& type = view.types[index];
    if (view.custom_width)
    {
        auto* values = resident_custom(view, slot);
        const auto* defaults = view.custom_defaults + static_cast<std::size_t>(index) * view.custom_width;
        for (unsigned int i = 0; i < view.custom_width; ++i)
            if (!view.conserved_custom[i])
                values[i] = defaults[i];
    }
    view.chemistry.persistent.chromatin.change_type(slot, view.chemistry.profiles, cell.type, index);
    cell.type = index;
    view.extrusion.change_type(slot, view.environment.types, index);
    view.footprints.adjust(slot, cell, view.environment.types, view.plate.attached(slot));
    view.metabolism.clear(slot);
    view.atp_rates.change_type(slot);
    view.biosynthesis.change_type(slot);
    view.hypoxia.reset(slot, type.hypoxia);
    cell.phase = type.live_phase;
    cell.elapsed = type.default_elapsed;
    if (view.nuclear_target)
        view.nuclear_target[slot] = type.transform_target_nuclear;
    if (view.damage)
        view.damage[slot] = type.damage;
    view.slot_profiles[slot].phenotype = type.phenotype_profile;
    if (view.migration_speed)
        view.migration_speed[slot] = type.motility.speed;
    if (auto* direction = view.motility_at(slot))
        *direction = {};
    if (view.bias_direction)
        for (int axis = 0; axis < 3; ++axis)
            view.bias_direction[slot].axes[axis] = type.motility.bias_direction[axis];
    resident_store_rates(view, slot, index, type.death_rates);
    if (view.substrate_profiles)
        view.substrate_profiles[slot] = 0;
    if (view.affinity_profiles)
        view.affinity_profiles[slot] = 0;
    if (view.attachment_limits)
        view.attachment_limits[slot] = type.attachment_limit;
    view.rule_state.change_type(slot);
}
} // namespace BioFVM
