#pragma once

#include "simulation/population/storage/columns.h"

namespace BioFVM
{
static KOKKOS_FUNCTION void resident_change_type(const resident_view& view, cell_slot slot, unsigned int index)
{
    auto& cell = view.cells[slot];
    const auto& type = view.cycle.types[index];
    view.custom_data.change_type(slot, index);
    view.chemistry.persistent.chromatin.change_type(slot, view.chemistry.profiles(), cell.type, index);
    cell.type = index;
    view.extrusion.change_type(slot, view.environment.types, index);
    view.footprints.adjust(slot, cell, view.environment.types, view.plate.attached(slot));
    view.metabolism.change_type(slot);
    view.atp_rates.change_type(slot);
    view.biosynthesis.change_type(slot);
    view.hypoxia.change_type(slot, type.hypoxia);
    view.temporal_adaptation.change_type(slot, type.motility);
    view.temporal_twiddle.change_type(slot, type.motility);
    view.temporal_memory.change_type(slot, type.motility);
    view.temporal_persistence.change_type(slot, type.motility, view.runtime.seed, cell.id);
    view.cycle.change_type(slot, cell, type);
    view.volume.change_type(slot, type.transform_target_nuclear);
    view.cell_damage.change_type(slot, type.damage);
    view.kinematics.change_type(slot, type.motility);
    view.rates.seed(slot, type.death_rates);
    view.substrates.change_type(slot);
    view.secretion.change_type(slot, index, view.substrates);
    view.adhesion.change_type(slot);
    view.attachment_limits.change_type(slot, type.attachment_limit);
    view.rule_state.change_type(slot);
}
} // namespace BioFVM
