#pragma once

#include "simulation/cell/forces.h"
#include "simulation/population/state.h"

namespace BioFVM
{
template<bool sorted>
struct resident_rule_contacts
{
    const resident_cell_state* cells;
    const resident_type* types;
    const cell_slot* sorted_slots;
    rule_contact_observation observation;
    unsigned int* touching;

    KOKKOS_FUNCTION void touch(cell_slot other) const
    {
        if (touching && cells[sorted ? sorted_slots[other] : other].death < 0)
            ++*touching;
    }

    KOKKOS_FUNCTION void operator()(cell_slot other, unsigned int) const
    {
        if (!observation.counts)
            return;
        const auto& neighbor = cells[sorted ? sorted_slots[other] : other];
        observation.add(neighbor.type, neighbor.death >= 0,
                        types[neighbor.type].is_apoptotic(neighbor.death));
    }
};
template<bool enabled, bool sorted>
static KOKKOS_FUNCTION auto begin_rule_contacts(const resident_view& view, cell_slot row, const cell_slot* sorted_slots)
{
    if constexpr (enabled)
        return resident_rule_contacts<sorted>{view.cells, view.types, sorted_slots,
            view.rule_state.contact_width ? view.rule_state.observe(row) : rule_contact_observation{},
            view.chemistry.begin_contacts(row)};
    else
        return ignore_pair_contact{};
}

template<bool implicit_bins, bool dynamic_parameters, class Geometry, bool sorted>
static KOKKOS_FUNCTION void observe_stationary_contacts(const resident_view& view, cell_slot row, cell_slot geometry_row,
    const Geometry& pairs, resident_rule_contacts<sorted> observe)
{
    const auto& cell = view.cells[row];
    if (cell.outside || (!observe.touching && !view.types[cell.type].observes_contacts))
        return;
    gpu_pair_result result{};
    visit_neighbor_cells<true, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
}
} // namespace BioFVM
