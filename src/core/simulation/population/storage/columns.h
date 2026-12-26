#pragma once

#include "simulation/population/state.h"
#include "simulation/population/storage/profiles/rate_writer.h"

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

static KOKKOS_FUNCTION real resident_secretion_rate(const resident_view& view, cell_slot slot, unsigned int substrate)
{
    const auto& cell = view.cells[slot];
    return view.secretion.rate(slot, cell.type, substrate, cell.death < 0, view.substrates);
}

static KOKKOS_FUNCTION real resident_death_rate(const resident_view& view, cell_slot slot, unsigned int model)
{
    return view.rates.read(slot, model, view.types[view.cells[slot].type].death_rates[model]);
}

template <class Transfer>
static KOKKOS_FUNCTION void resident_inherited_columns(const resident_view& view, Transfer transfer)
{
    transfer(view.slot_profiles, &resident_seed::profiles);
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

static KOKKOS_FUNCTION void resident_seed_columns(const resident_view& view, cell_slot slot, const resident_seed& seed,
                                                 custom_seed source, substrate_seed profiles = substrate_seed::defaults)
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
    view.substrates.seed(slot, profiles);
    view.secretion.seed(slot, seed.state.type, view.substrates);
    view.rates.seed(slot, seed.death_rates);
    view.hypoxia.seed(slot, view.types[seed.state.type].hypoxia);
    view.internalized.seed(slot);
    view.intracellular.seed(slot, seed.state.type, seed.state.total_volume);
    view.chemistry.seed(slot, seed.state.type, seed.state.phase, seed.state.total_volume,
                        view.seed, view.cells[slot].id, seed.volume.nuclear);
    view.metabolism.seed(slot);
    view.atp_rates.seed(slot);
    view.buffer.seed(slot);
    view.biosynthesis.seed(slot);
    view.custom_data.seed(slot, seed.state.type, source);
    view.lineage.seed(slot, view.cells[slot].id);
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
    view.rates.copy(from, to);
}
} // namespace BioFVM
