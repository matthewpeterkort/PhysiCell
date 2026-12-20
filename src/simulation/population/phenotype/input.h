#pragma once

#include "rules.h"
#include "simulation/population/state.h"

namespace BioFVM
{
static KOKKOS_FUNCTION gpu_phenotype_input resident_phenotype_input(const resident_view& view, cell_slot slot)
{
    const auto& cell = view.cells[slot];
    const auto& state = view.volume(slot);
    const auto nuclear_target = view.nuclear_target ? view.nuclear_target[slot] :
        (cell.death < 0 ? view.types[cell.type].transform_target_nuclear : real(0));
    const auto ids = view.slot_profiles ? view.slot_profiles[slot] : view.phase_profiles[cell.phase];
    const auto& rates = view.volume_profiles[ids.volume];
    const auto& profile = view.phenotype_profiles[ids.phenotype];
    return {cell.total_volume, state.nuclear, state.fluid, state.nuclear_solid, state.cytoplasmic_solid,
        view.calcified ? view.calcified[slot] : real(0), profile.target_fluid, nuclear_target, profile.target_ratio,
        rates.fluid, rates.nuclear, rates.cytoplasmic, rates.calcification,
        view.damage ? view.damage[slot] : real(0),
        resident_rule_rate(view, slot, resident_behavior::damage_rate, 0, profile.damage),
        resident_rule_rate(view, slot, resident_behavior::damage_repair_rate, 0, profile.repair)};
}
} // namespace BioFVM
