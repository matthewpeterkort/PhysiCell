#include "simulation/population/lifecycle/division/daughter.h"
#include "simulation/population/lifecycle/removal/relocate.h"
#include "simulation/population/lifecycle/commit.h"
#include "simulation/population/mechanics/springs/links.h"
#include "simulation/population/phenotype/cycle/type_change.h"
#include "simulation/cell/mechanics/motion/movement.h"
#include "simulation/spatial/bin_membership.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace BioFVM
{
// Selection is stable. Reserve the entire range once so daughter IDs, slots and
// random streams are independent of the order in which blocks execute.
void resident_reserve_births(resident_view view, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_reserve_births", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        if (!view.control->exhausted)
        {
            view.control->reserve_daughters(view.capacity, *selected_count);
            view.control->population_events &= ~division_event;
        }
    });
}

void resident_apply_births(std::size_t work_items, resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                             const cell_slot* parents, const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_apply_births", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto births = *selected_count;
        const auto& control = *view.control;
        if (rank >= births || control.exhausted)
            return;
        resident_divide_cell(view, grids, epoch, parents[rank],
                             control.count - births + rank, control.next_id - births + rank);
    });
}

// These removals are in ascending slot order. Rank i would normally take
// the cell at old_count - 1 - i. Store the inverse of that assignment.
void resident_index_removals(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_index_removals", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
        const auto slot = pending.slots[rank];
        view.lineage.record_loss(view.cells[slot].id);
        view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular);
        pending.indices[slot] = rank;
        if (rank == 0)
        {
            view.control->count -= removed;
            view.control->population_events = 0;
        }
    });
}

void resident_fill_vacancies(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_fill_vacancies", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto rank = static_cast<cell_slot>(flat);
        const auto removed = *selected_count;
        if (view.control->exhausted || rank >= removed)
            return;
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
    });
}

// Linked mechanics and swap-removal mutate state shared by multiple events.
void resident_commit_population(resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                                  bool divide, resident_removals pending,
                                                  const cell_slot* selected_count)
{
    Kokkos::parallel_for("resident_commit_population", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        auto& control = *view.control;
        const bool ordered_removals = !divide && selected_count;
        auto removal_count = ordered_removals ? *selected_count : control.interaction_removals;
        if (control.exhausted || !(ordered_removals ? removal_count : control.population_events))
            return;
        control.population_events = 0;
        auto* removals = pending.slots;
        if (!divide)
            for (cell_slot i = 0; i < removal_count; ++i)
            {
                const auto slot = removals[i];
                view.cells[slot].remove = true;
                pending.indices[slot] = i;
            }
        if (divide)
        {
            const auto events = *selected_count;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].attack_stop_pending)
                {
                    resident_stop_attack(view, row);
                    view.cells[row].attack_stop_pending = false;
                }
                if (view.cells[row].divide)
                {
                    if (!control.reserve_daughters(view.capacity, 1))
                        return;
                    resident_divide_cell(view, grids, epoch, row, control.count - 1, control.next_id - 1);
                }
            }
            removal_count = 0;
            for (cell_slot event = 0; event < events; ++event)
            {
                const auto row = removals[event];
                if (view.cells[row].remove)
                {
                    pending.indices[row] = removal_count;
                    removals[removal_count++] = row;
                }
            }
        }

        for (cell_slot i = 0; i < removal_count; ++i)
        {
            const auto slot = removals[i];
            view.lineage.record_loss(view.cells[slot].id);
            view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular);
            resident_disconnect(view, slot);
            resident_remove_from_bin(view, slot);
            const auto tail = --control.count;
            if (slot != tail)
            {
                if (view.cells[tail].remove)
                {
                    const auto tail_removal = pending.indices[tail];
                    removals[tail_removal] = slot;
                    pending.indices[slot] = tail_removal;
                }
                resident_relocate_edges(view, tail, slot);
                resident_move_tail(view, tail, slot);
                if (view.members)
                {
                    const auto member = view.members[tail];
                    view.members[slot] = member;
                    resident_replace_bin_slot(view, slot, member);
                }
            }
        }
    });
}
} // namespace BioFVM
