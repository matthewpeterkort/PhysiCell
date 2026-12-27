#pragma once

#include "simulation/population/state.h"

namespace BioFVM
{
inline constexpr unsigned int invalid_division_probabilities = 2u;
struct resident_population_event
{
    resident_runtime runtime;
    resident_cell_rows cells;
    unsigned int mask;

    KOKKOS_FUNCTION resident_population_event(const resident_view& view, unsigned int events)
        : runtime(view.runtime), cells(view.cells), mask(events)
    {
    }

    KOKKOS_FUNCTION bool operator()(cell_slot row) const
    {
        if (!(runtime.control->population_events & mask) || runtime.control->exhausted || row >= runtime.control->count)
            return false;
        return ((mask & division_event) && cells[row].divide) ||
               ((mask & removal_event) && cells[row].remove) ||
               ((mask & stop_attack_event) && cells[row].attack_stop_pending);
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
