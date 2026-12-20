#pragma once

#include "simulation/population_setup.h"
#include "simulation/population/state.h"
#include "simulation/cell/random.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace BioFVM
{
template<class Profile>
struct resident_profile_table
{
    using key_type = std::array<std::uint64_t, sizeof(Profile) / sizeof(std::uint64_t)>;
    struct key_hash
    {
        std::size_t operator()(const key_type& key) const noexcept
        {
            std::uint64_t hash = 0;
            for (const auto bits : key)
                hash = mix_random_bits(hash ^ bits);
            return static_cast<std::size_t>(hash);
        }
    };
    std::unordered_map<key_type, unsigned int, key_hash> indices;
    std::vector<Profile> values;

    static key_type key(const Profile& profile)
    {
        return Kokkos::bit_cast<key_type>(profile);
    }

    unsigned int intern(const Profile& profile)
    {
        const auto [entry, inserted] = indices.try_emplace(key(profile), values.size());
        if (inserted)
            values.push_back(profile);
        return entry->second;
    }
};

static resident_volume_profile volume_profile(const gpu_phenotype_input& input)
{
    return {input.fluid_rate, input.nuclear_rate, input.cytoplasmic_rate, input.calcification_rate};
}

static KOKKOS_FUNCTION resident_profile_ids death_profiles(resident_entry entry,
    const resident_death& death, const resident_target_transitions& targets)
{
    if (entry == resident_entry::lysis)
        return {death.lysed_volume_profile, targets.lysis};
    return {death.volume_profile, entry == resident_entry::necrosis ? targets.necrosis : targets.apoptosis};
}

struct resident_profile_tables
{
    resident_profile_table<resident_volume_profile> volume;
    resident_profile_table<resident_phenotype_profile> phenotype;

    resident_target_transitions transition(unsigned int index)
    {
        const auto profile = phenotype.values[index];
        const auto target = [&](real fluid, real ratio) {
            return phenotype.intern({profile.damage, profile.repair, fluid, ratio});
        };
        return {target(0.0, 0.0), target(real(1), 0.0), target(0.0, profile.target_ratio)};
    }

    void upload(gpu_resident_cells& p)
    {
        // Death changes volume targets without changing the cell's own
        // damage and repair coefficients. Lysis retains the previous ratio.
        // Include newly interned targets so every transition is defined.
        std::vector<resident_target_transitions> transitions;
        if (p.view.slot_profiles)
            for (unsigned int i = 0; i < phenotype.values.size(); ++i)
                transitions.push_back(transition(i));
        p.view.volume_profiles = p.volume_profiles.upload(volume.values);
        p.view.phenotype_profiles = p.phenotype_profiles.upload(phenotype.values);
        p.view.target_transitions = p.target_transitions.upload(transitions);
    }

    resident_seed pack(const resident_cell& cell)
    {
        resident_seed result{};
        result.substrate_profile = cell.substrate_profile;
        result.affinity_profile = cell.affinity_profile;
        result.attachment_limit = cell.attachment_limit;
        static_cast<resident_cell_attributes&>(result.state) = cell;
        result.state.radius = cell.radius;
        result.state.elapsed = cell.elapsed;
        std::copy_n(cell.previous_velocity, 3, result.state.previous_velocity);
        result.rupture_volume = cell.rupture_volume;
        const auto& p = cell.phenotype;
        result.state.total_volume = p.total;
        result.volume = {p.nuclear, p.fluid, p.nuclear_solid, p.cytoplasmic_solid};
        result.profiles = {volume.intern(volume_profile(p)),
            phenotype.intern({p.damage_rate, p.repair_rate, p.target_fluid, p.target_ratio})};
        result.pressure = cell.pressure;
        result.geometry_type = cell.geometry_type;
        result.nuclei = cell.nuclei;
        result.speed = cell.speed;
        result.damage = p.damage;
        result.calcified = p.calcified;
        std::copy_n(cell.motility, 3, result.motility.axes);
        result.nuclear_target = p.target_nuclear;
        result.cytoplasmic_target = cell.cytoplasmic_target;
        std::copy_n(cell.orientation, 3, result.orientation.axes);
        std::copy_n(cell.bias_direction, 3, result.bias_direction.axes);
        std::copy_n(cell.secretion, resident_max_substrates, result.secretion);
        std::copy_n(cell.death_rates, resident_death_models, result.death_rates);
        return result;
    }
};

static std::vector<resident_type> prepare_profile_types(const Population_Setup& initial,
                                                        resident_profile_tables& profiles)
{
    auto types = initial.types;
    for (auto& type : types)
    {
        type.phenotype_profile = profiles.phenotype.intern({type.damage_rate, type.repair_rate,
            type.transform_target_fluid, type.transform_target_ratio});
        for (auto& death : type.deaths)
        {
            death.volume_profile = profiles.volume.intern({
                death.fluid_rate, death.nuclear_rate, death.cytoplasmic_rate, death.calcification_rate});
            death.lysed_volume_profile = profiles.volume.intern({
                death.lysed_fluid_rate, death.nuclear_rate, death.cytoplasmic_rate, death.calcification_rate});
        }
    }
    return types;
}

// When a phase uniquely determines both coefficient rows, its index is
// already sufficient. Walk the configured death transitions once and reject
// sharing if two histories can reach one phase with different coefficients.
static bool resolve_phase_profiles(const Population_Setup& model, std::span<const resident_type> types,
    std::span<const resident_seed> seeds, resident_profile_tables& tables, std::vector<resident_profile_ids>& rows)
{
    if (!model.cells.empty() || model.transformations_enabled || model.asymmetric_enabled ||
        seeds.size() != types.size())
        return false;
    const auto missing = std::numeric_limits<unsigned int>::max();
    rows.assign(model.phases.size(), {missing, missing});
    std::vector<unsigned int> pending;
    for (const auto& seed : seeds)
    {
        const auto& type = types[seed.state.type];
        const auto live = type.live_phase;
        if (seed.state.death >= 0 || seed.state.phase != live || rows[live].volume != missing)
            return false;
        const auto& cycle = model.phases[live].cycle;
        for (auto i = cycle.first_link; i < cycle.end_link; ++i)
            if (model.links[i].destination != 0)
                return false;
        rows[live] = seed.profiles;

        for (const auto& death : type.deaths)
        {
            const auto visit = [&](unsigned int phase, resident_profile_ids previous) {
                const auto entry = model.phases[phase].entry;
                const auto next = entry == resident_entry::none || entry == resident_entry::double_volume_targets ?
                    previous : death_profiles(entry, death, tables.transition(previous.phenotype));
                auto& current = rows[phase];
                if (current.volume == missing)
                {
                    current = next;
                    pending.push_back(phase);
                }
                return current.volume == next.volume && current.phenotype == next.phenotype;
            };
            if (!visit(death.first_phase, seed.profiles))
                return false;
            while (!pending.empty())
            {
                const auto phase = pending.back();
                pending.pop_back();
                const auto& active = model.phases[phase].cycle;
                if (active.remove)
                    continue;
                for (auto i = active.first_link; i < active.end_link; ++i)
                    if (!visit(death.first_phase + model.links[i].destination, rows[phase]))
                        return false;
            }
        }
    }
    return true;
}

static void bind_profiles(gpu_resident_cells& p, const Population_Setup& model,
    std::span<const resident_type> types, std::span<const resident_seed> seeds, resident_profile_tables& tables)
{
    std::vector<resident_profile_ids> by_phase;
    if (resolve_phase_profiles(model, types, seeds, tables, by_phase))
        p.view.phase_profiles = p.profiles.upload(by_phase);
    else
        p.view.slot_profiles = p.columns.allocate<resident_profile_ids>(p.view.capacity);
}
} // namespace BioFVM
