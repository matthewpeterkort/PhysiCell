#pragma once

#include "simulation/population/lifecycle/commit.h"
#include "simulation/spatial/bin_membership.h"

namespace BioFVM
{
// The radix keys are dead during commit. Use them as a reverse index for
// pending removals so a displaced tail can still be removed in event order.
KOKKOS_INLINE_FUNCTION void resident_move_tail(const resident_view& view, cell_slot tail, cell_slot slot)
{
    view.custom_data.relocate(tail, slot);
    view.cells[slot] = view.cells[tail];
    resident_copy_columns(view, tail, slot);
    view.internalized.relocate(tail, slot);
    view.substrates.relocate(tail, slot);
    view.secretion.relocate(tail, slot);
    view.hypoxia.relocate(tail, slot);
    view.metabolism.relocate(tail, slot);
    view.atp_rates.relocate(tail, slot);
    view.buffer.relocate(tail, slot);
    view.biosynthesis.relocate(tail, slot);
    if (view.plate) view.plate[slot] = view.plate[tail];
    if (view.extrusion) view.extrusion[slot] = view.extrusion[tail];
    if (view.footprints) view.footprints[slot] = view.footprints[tail];
    view.intracellular.relocate(tail, slot);
    view.chemistry.relocate(tail, slot);
    view.lineage.relocate(tail, slot);
    view.rule_state.relocate(tail, slot);
    if (view.nuclei)
        view.nuclei[slot] = view.nuclei[tail];
    if (view.pressure)
        view.pressure[slot] = view.pressure[tail];
    if (view.orientation)
        view.orientation[slot] = view.orientation[tail];
    view.locations[slot] = view.locations[tail];
}
}
