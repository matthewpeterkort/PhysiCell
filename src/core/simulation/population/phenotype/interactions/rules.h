#pragma once

#include "simulation/population/storage/columns.h"
#include "simulation/field/device/diffusion/gradient.h"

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
    sheet_rule_signals sheet;

    KOKKOS_FUNCTION real operator()(const gpu_rule_signal& input) const
    {
        switch (input.source)
        {
        case gpu_rule_input::substrate:
            return density[static_cast<std::size_t>(input.index) * voxels + voxel];
        case gpu_rule_input::pressure: return view.kinematics.pressure(slot);
        case gpu_rule_input::damage: return view.cell_damage.value(slot);
        case gpu_rule_input::dead: return view.cells[slot].death >= 0 ? real(1) : real(0);
        case gpu_rule_input::constant_zero: return 0;
        case gpu_rule_input::internalized:
            return view.internalized.read(slot, input.index);
        case gpu_rule_input::metabolic_flux:
            return view.metabolism.row(slot)[input.index];
        case gpu_rule_input::intracellular:
            return view.intracellular.concentration(slot, input.index, view.cells[slot].volume.total_volume);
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
        case gpu_rule_input::volume: return view.cells[slot].volume.total_volume;
        case gpu_rule_input::sheet_area: return sheet.area(slot);
        case gpu_rule_input::sheet_local_area: return sheet.local_area(slot);
        case gpu_rule_input::sheet_free_edge_fraction: return sheet.free_edge_fraction(slot);
        case gpu_rule_input::custom_scalar: return view.custom_data.read(slot, input.index);
        case gpu_rule_input::time: return time;
        case gpu_rule_input::attacking: return view.attacks && view.attacks.target(slot) != gpu_no_contact ? real(1) : real(0);
        case gpu_rule_input::damage_delivered: return view.attacks ? view.attacks.delivered(slot) : real(0);
        case gpu_rule_input::total_attack_time: return view.attacks ? view.attacks.time(slot) : real(0);
        case gpu_rule_input::apoptotic:
        case gpu_rule_input::necrotic:
        {
            const auto& cell = view.cells[slot];
            if (cell.death < 0)
                return 0;
            const bool apoptotic = view.cycle.types[cell.type].is_apoptotic(cell.death);
            return apoptotic == (input.source == gpu_rule_input::apoptotic) ? real(1) : real(0);
        }
        case gpu_rule_input::contact:
            return real(view.rule_state.contact(slot, input.index));
        }
        return 0;
    }
};

struct resident_transformation_rates
{
    const resident_view& view;
    cell_slot slot;
    unsigned int first_rate;

    KOKKOS_FUNCTION real operator()(unsigned int rate) const
    {
        return view.rule_value(slot, resident_behavior::transformation, rate - first_rate, view.cycle.transformations[rate]);
    }
};

} // namespace BioFVM
