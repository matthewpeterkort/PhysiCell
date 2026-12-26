#pragma once

#include "simulation/population/state.h"

namespace BioFVM
{
inline constexpr unsigned int invalid_division_probabilities = 2u;
struct resident_population_event
{
    resident_view view;
    unsigned int mask = division_event | removal_event | stop_attack_event;

    KOKKOS_FUNCTION bool operator()(cell_slot row) const
    {
        if (!(view.control->population_events & mask) || view.control->exhausted || row >= view.control->count)
            return false;
        return ((mask & division_event) && view.cells[row].divide) ||
               ((mask & removal_event) && view.cells[row].remove) ||
               ((mask & stop_attack_event) && view.cells[row].attack_stop_pending);
    }
};

struct resident_removals
{
    cell_slot* slots;
    cell_slot* indices;

    KOKKOS_FUNCTION void retarget(cell_slot from, cell_slot to) const
    {
        const auto rank = indices[from];
        slots[rank] = to;
        indices[to] = rank;
    }
};

void resident_reserve_births(resident_view view, const cell_slot* selected_count);
void resident_apply_births(std::size_t work_items, resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                             const cell_slot* parents, const cell_slot* selected_count);
void resident_index_removals(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count);
void resident_fill_vacancies(std::size_t work_items, resident_view view, resident_removals pending,
                                               const cell_slot* selected_count);
void resident_commit_population(resident_view view, gpu_motion_step grids, std::uint64_t epoch,
                                                  bool divide, resident_removals pending,
                                                  const cell_slot* selected_count = nullptr);
} // namespace BioFVM
