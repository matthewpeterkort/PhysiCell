#pragma once

#include "simulation/population/lifecycle/commit.h"
#include "simulation/population/storage/columns.h"
#include "simulation/mechanics/population/springs/links.h"
#include "simulation/spatial/bin_membership.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION void resident_move_tail(const resident_view& view, cell_slot tail, cell_slot slot)
{
    view.adhesion.relocate(tail, slot);
    view.attachment_limits.relocate(tail, slot);
    view.cell_damage.relocate(tail, slot);
    view.custom_data.relocate(tail, slot);
    view.cells[slot] = view.cells[tail];
    resident_copy_columns(view, tail, slot);
    view.metabolism.relocate(tail, slot);
    view.atp_rates.relocate(tail, slot);
    view.buffer.relocate(tail, slot);
    view.biosynthesis.relocate(tail, slot);
    view.plate.relocate(tail, slot);
    view.extrusion.relocate(tail, slot);
    view.footprints.relocate(tail, slot);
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

KOKKOS_INLINE_FUNCTION void resident_fill_vacancy(const resident_view& view, resident_removals pending,
                                                   cell_slot removed, cell_slot rank)
{
    const auto slot = pending.slots[rank];
    const auto keep = view.control->count;
    if (slot >= keep)
        return;

    // Only the retained prefix is written. Each missing slot follows a
    // disjoint chain through the immutable tail until it finds a survivor.
    // This produces the same permutation as sequential swap removal.
    // The old tail stays mapped until every vacancy is filled. The new
    // count bounds destinations only. The old count bounds every source.
    const auto last = keep + removed - 1;
    auto source = last - rank;
    while (view.cells[source].remove)
        source = last - pending.indices[source];
    resident_move_tail(view, source, slot);
}

// The radix keys are dead during commit. Use them as a reverse index for
// pending removals so a displaced tail can still be removed in event order.
KOKKOS_INLINE_FUNCTION void resident_remove_linked(const resident_view& view, resident_removals pending,
                                                   cell_slot slot)
{
    view.lineage.record_loss(view.cells[slot].id);
    view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular);
    resident_disconnect(view, slot);
    resident_remove_from_bin(view, slot);
    const auto tail = --view.control->count;
    if (slot != tail)
    {
        if (view.cells[tail].remove)
            pending.retarget(tail, slot);
        resident_relocate_edges(view, tail, slot);
        resident_move_tail(view, tail, slot);
        resident_relocate_bin(view, tail, slot);
    }
}
}
