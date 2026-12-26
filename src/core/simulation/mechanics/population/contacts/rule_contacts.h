#pragma once

#include "simulation/mechanics/contact/forces.h"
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
        if (!observation.enabled())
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
        return resident_rule_contacts<sorted>{view.cells.data(), view.cycle.types, sorted_slots,
            view.rule_state.observe(row),
            view.chemistry.persistent.membrane_contacts.begin(row)};
    else
        return ignore_pair_contact{};
}

template<bool implicit_bins, bool dynamic_parameters, class Geometry, class Observer>
static KOKKOS_FUNCTION void observe_stationary_contacts(const resident_view& view, cell_slot row, cell_slot geometry_row,
    const Geometry& pairs, Observer observe)
{
    const auto& cell = view.cells[row];
    if (cell.outside) return;
    gpu_pair_result result{};
    if (pairs.axial && view.kinematics.pressure_values())
    {
        // A lateral constraint reacts against the load. Keep the pressure
        // and contact observations but discard the proposed velocity.
        visit_neighbor_cells<false, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
        view.kinematics.record_pressure(row, result.pressure);
    }
    else if constexpr (requires { observe.touching; })
    {
        if (observe.touching || view.cycle.types[cell.type].observes_contacts)
            visit_neighbor_cells<true, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
    }
}
} // namespace BioFVM
