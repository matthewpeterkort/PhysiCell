#pragma once

#include "simulation/population/state.h"
#include "rate_writer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace BioFVM
{
// Reserve a dense column only when a behavior can write it or the seed
// differs from the default. Inspect arbitrary imported seeds in one pass.
static constexpr unsigned int resident_transfer_rows = 65536;

static KOKKOS_FUNCTION real* resident_custom(const resident_view& view, cell_slot slot)
{
    return view.custom_values + static_cast<std::size_t>(slot) * view.custom_width;
}

static KOKKOS_FUNCTION real resident_secretion_rate(const resident_view& view, cell_slot slot, unsigned int substrate)
{
    if (view.cells[slot].exchange_pending)
        return 0;
    if (const auto* column = view.rates[substrate])
        return column[slot];
    const auto& cell = view.cells[slot];
    return cell.death < 0 ? view.types[cell.type].secretion[substrate] : real(0);
}

static KOKKOS_FUNCTION real resident_death_rate(const resident_view& view, cell_slot slot, unsigned int model)
{
    if (const auto* column = view.rates[resident_max_substrates + model])
        return column[slot];
    return view.types[view.cells[slot].type].death_rates[model];
}

static KOKKOS_FUNCTION void resident_set_rate(const resident_view& view, cell_slot slot, unsigned int index, real value)
{
    write_resident_rate(view.rates, slot, index, value);
}

static KOKKOS_FUNCTION void resident_copy_rates(const resident_view& view, cell_slot from, cell_slot to)
{
    for (auto* column : view.rates)
        if (column)
            column[to] = column[from];
}

static KOKKOS_FUNCTION void resident_store_rates(const resident_view& view, cell_slot slot,
                                            const real* secretion, const real* death)
{
    for (unsigned int s = 0; s < view.substrates_count; ++s)
        resident_set_rate(view, slot, s, secretion[s]);
    for (unsigned int d = 0; d < resident_death_models; ++d)
        resident_set_rate(view, slot, resident_max_substrates + d, death[d]);
}

template <class Transfer>
static KOKKOS_FUNCTION void resident_inherited_columns(const resident_view& view, Transfer transfer)
{
    transfer(view.slot_profiles, &resident_seed::profiles);
    transfer(view.substrate_profiles, &resident_seed::substrate_profile);
    transfer(view.affinity_profiles, &resident_seed::affinity_profile);
    transfer(view.attachment_limits, &resident_seed::attachment_limit);
    transfer(view.geometry_type, &resident_seed::geometry_type);
    transfer(view.migration_speed, &resident_seed::speed);
    transfer(view.damage, &resident_seed::damage);
    transfer(view.calcified, &resident_seed::calcified);
    transfer(view.rupture_volume, &resident_seed::rupture_volume);
    transfer(view.bias_direction, &resident_seed::bias_direction);
    transfer(view.nuclear_target, &resident_seed::nuclear_target);
    transfer(view.cytoplasmic_target, &resident_seed::cytoplasmic_target);
}

static KOKKOS_FUNCTION void resident_seed_columns(const resident_view& view, cell_slot slot, const resident_seed& seed)
{
    resident_inherited_columns(view, [&](auto* column, auto member) {
        if (column)
            column[slot] = seed.*member;
    });
    if (view.nuclei)
        view.nuclei[slot] = seed.nuclei;
    if (view.pressure)
        view.pressure[slot] = seed.pressure;
    if (auto* direction = view.motility_at(slot))
        *direction = seed.motility;
    resident_store_rates(view, slot, seed.secretion, seed.death_rates);
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            view.internalized_at(slot)[s] = real(0);
    view.intracellular.seed(slot, seed.state.type, seed.state.total_volume);
    view.chemistry.seed(slot, seed.state.type, seed.state.phase, seed.state.total_volume,
                        view.seed, view.cells[slot].id);
    view.metabolism.clear(slot);
    view.atp_rates.seed(slot);
    view.buffer.seed(slot);
    view.biosynthesis.seed(slot);
    view.rule_state.seed(slot);
}

// These columns follow their owner both on inheritance and on swap removal.
static KOKKOS_FUNCTION void resident_copy_columns(const resident_view& view, cell_slot from, cell_slot to)
{
    view.volumes[to] = view.volumes[from];
    resident_inherited_columns(view, [&](auto* column, auto) {
        if (column)
            column[to] = column[from];
    });
    if (auto* direction = view.motility_at(to))
        *direction = view.motility_or_zero(from);
    resident_copy_rates(view, from, to);
    if (view.internalized_substrates)
        for (unsigned int s = 0; s < view.substrates_count; ++s)
            view.internalized_at(to)[s] = view.internalized_at(from)[s];
    view.hypoxia.copy(from, to);
}
} // namespace BioFVM
