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
    return view.rates.read(slot, model, view.cycle.types[view.cells[slot].type].death_rates[model]);
}

static KOKKOS_FUNCTION void resident_seed_columns(const resident_view& view, cell_slot slot, const resident_seed& seed,
                                                 custom_seed source, substrate_seed profiles = substrate_seed::defaults)
{
    view.cycle.seed(slot, seed.profiles);
    view.volume.seed(slot, seed.volume);
    view.kinematics.seed(slot, seed.kinematics);
    view.substrates.seed(slot, profiles);
    view.secretion.seed(slot, seed.state.type, view.substrates);
    view.rates.seed(slot, seed.death_rates);
    view.hypoxia.seed(slot, view.cycle.types[seed.state.type].hypoxia);
    view.temporal_adaptation.seed(slot, view.cycle.types[seed.state.type].motility);
    view.temporal_twiddle.seed(slot, view.cycle.types[seed.state.type].motility);
    view.temporal_memory.seed(slot, view.cycle.types[seed.state.type].motility);
    view.temporal_persistence.seed(slot, view.cycle.types[seed.state.type].motility, view.runtime.seed,
                                   view.cells[slot].id);
    view.internalized.seed(slot);
    view.intracellular.seed(slot, seed.state.type, seed.state.volume.total_volume);
    view.chemistry.seed(slot, seed.state.type, seed.state.phase, seed.state.volume.total_volume,
                        view.runtime.seed, view.cells[slot].id, seed.volume.components.nuclear);
    view.metabolism.seed(slot);
    view.atp_rates.seed(slot);
    view.buffer.seed(slot);
    view.biosynthesis.seed(slot);
    view.custom_data.seed(slot, seed.state.type, source);
    view.lineage.seed(slot, view.cells[slot].id);
    view.rule_state.seed(slot);
    view.adhesion.seed(slot, seed.adhesion);
    view.attachment_limits.seed(slot, seed.adhesion.limit());
    view.cell_damage.seed(slot, seed.cell_damage);
    view.attacks.seed(slot);
    view.springs.seed(slot);
}

} // namespace BioFVM
