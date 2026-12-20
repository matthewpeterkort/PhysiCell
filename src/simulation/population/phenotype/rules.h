#pragma once

#include "simulation/population/storage/columns.h"
#include "simulation/field/gradient.h"

namespace BioFVM
{
struct resident_signal_reader
{
    const resident_view& view;
    const real* density;
    unsigned int voxels;
    unsigned int voxel;
    cell_slot slot;
    unsigned int nx, ny, nz;
    gpu_gradient_spacing spacing;
    real time;

    KOKKOS_FUNCTION real operator()(const gpu_rule_signal& input) const
    {
        switch (input.source)
        {
        case gpu_rule_input::substrate:
            return density[static_cast<std::size_t>(input.index) * voxels + voxel];
        case gpu_rule_input::pressure: return view.pressure[slot];
        case gpu_rule_input::damage: return view.damage[slot];
        case gpu_rule_input::dead: return view.cells[slot].death >= 0 ? real(1) : real(0);
        case gpu_rule_input::constant_zero: return 0;
        case gpu_rule_input::internalized:
            return view.internalized_substrates ? view.internalized_at(slot)[input.index] : real(0);
        case gpu_rule_input::metabolic_flux:
            return view.metabolism.row(slot)[input.index];
        case gpu_rule_input::intracellular:
            return view.intracellular.concentration(slot, input.index, view.cells[slot].total_volume);
        case gpu_rule_input::hypoxia_memory:
            return view.hypoxia.value(slot);
        case gpu_rule_input::atp_flux:
            return view.atp_rates.read(slot, input.index, view.cells[slot].type,
                                       view.metabolism.row(slot));
        case gpu_rule_input::extracellular_ph:
            return view.buffer.read(slot);
        case gpu_rule_input::biomass_flux:
            return view.biosynthesis.read_biomass(slot);
        case gpu_rule_input::gradient:
        {
            real gradient[3];
            sample_gradient(density, nx, ny, nz, voxels, voxel, input.index, spacing, gradient);
            return sqrt(gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2]);
        }
        case gpu_rule_input::volume: return view.cells[slot].total_volume;
        case gpu_rule_input::custom_scalar: return resident_custom(view, slot)[input.index];
        case gpu_rule_input::time: return time;
        case gpu_rule_input::attacking: return view.attacks && view.attacks[slot].target != gpu_no_contact ? real(1) : real(0);
        case gpu_rule_input::damage_delivered: return view.attacks ? view.attacks[slot].delivered : real(0);
        case gpu_rule_input::total_attack_time: return view.attacks ? view.attacks[slot].time : real(0);
        case gpu_rule_input::apoptotic:
        case gpu_rule_input::necrotic:
        {
            const auto& cell = view.cells[slot];
            if (cell.death < 0)
                return 0;
            const bool apoptotic = view.types[cell.type].is_apoptotic(cell.death);
            return apoptotic == (input.source == gpu_rule_input::apoptotic) ? real(1) : real(0);
        }
        case gpu_rule_input::contact:
            return real(view.rule_state.contacts_at(slot)[input.index]);
        }
        return 0;
    }
};

// Attack and transformation rates are updated at phenotype time and retain
// their values until the next evaluation or a type change.
static KOKKOS_FUNCTION real resident_rule_rate(const resident_view& view, cell_slot slot,
                                          resident_behavior behavior, unsigned int index, real base)
{
    return view.rule_value(slot, behavior, index, base);
}

struct resident_transformation_rates
{
    const resident_view& view;
    cell_slot slot;
    unsigned int first_rate;

    KOKKOS_FUNCTION real operator()(unsigned int rate) const
    {
        return resident_rule_rate(view, slot, resident_behavior::transformation,
                                  rate - first_rate, view.transformations[rate]);
    }
};

template<bool sorted>
struct resident_rule_contacts
{
    const resident_cell_state* cells;
    const resident_type* types;
    const cell_slot* sorted_slots;
    rule_contact_observation observation;

    KOKKOS_FUNCTION void operator()(cell_slot other, unsigned int) const
    {
        const auto& neighbor = cells[sorted ? sorted_slots[other] : other];
        observation.add(neighbor.type, neighbor.death >= 0,
                        types[neighbor.type].is_apoptotic(neighbor.death));
    }
};
template<bool enabled, bool sorted>
static KOKKOS_FUNCTION auto begin_rule_contacts(const resident_view& view, cell_slot row, const cell_slot* sorted_slots)
{
    if constexpr (enabled)
        return resident_rule_contacts<sorted>{view.cells, view.types, sorted_slots, view.rule_state.observe(row)};
    else
        return ignore_pair_contact{};
}

template<bool implicit_bins, bool dynamic_parameters, class Geometry, bool sorted>
static KOKKOS_FUNCTION void observe_stationary_contacts(const resident_view& view, cell_slot row, cell_slot geometry_row,
    const Geometry& pairs, resident_rule_contacts<sorted> observe)
{
    const auto& cell = view.cells[row];
    if (cell.outside || !view.types[cell.type].observes_contacts)
        return;
    gpu_pair_result result{};
    visit_neighbor_cells<true, implicit_bins, dynamic_parameters>(pairs, geometry_row, result, nullptr, observe);
}
} // namespace BioFVM
