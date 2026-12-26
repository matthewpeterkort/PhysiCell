#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/mechanics/population/attacks/graph.h"
#include "simulation/mechanics/population/springs/graph.h"
#include "simulation/mechanics/population/contacts/parameters.h"
#include "simulation/mechanics/population/contacts/interaction_mode.h"
#include "simulation/mechanics/contact/geometry.h"
#include "gpu/device_buffer.h"

namespace BioFVM
{
struct spring_requirements
{
    unsigned int degree;
    bool automatic, attacks;
};

class springs_storage
{
    friend struct springs_binding;
    device_buffer<unsigned int> counts;
    device_buffer<cell_slot> targets, candidates;
    device_buffer<unsigned char> masks;

  public:
    void distribute(auto spread) { spread(counts, targets, masks, candidates); }
    cell_slot* detachments() const { return candidates.data(); }
};

struct springs_binding
{
    using view_type = resident_spring_graph;
    using storage_type = springs_storage;
    using requirements_type = spring_requirements;

    static view_type bind(const requirements_type& plan, storage_type& storage, cell_slot capacity)
    {
        if (!plan.degree) return {};
        if (capacity > std::numeric_limits<std::size_t>::max() / plan.degree)
            throw std::length_error("Spring storage exceeds the addressable slot range");
        const auto edges = spring_row_offset(capacity, plan.degree);
        storage.counts.reserve(capacity);
        storage.targets.reserve(edges);
        if (plan.automatic)
        {
            storage.candidates.reserve(edges);
            if (plan.attacks) storage.masks.reserve(edges);
        }
        return {storage.counts.data(), storage.targets.data(), storage.masks.data(), plan.degree};
    }
};

class attacks_storage
{
    friend struct attacks_binding;
    device_buffer<resident_attack_state> records;
    device_buffer<attack_links> index;

  public:
    void distribute(auto spread) { spread(records, index); }
};

struct attacks_binding
{
    using view_type = resident_attack_graph;
    using storage_type = attacks_storage;
    using requirements_type = bool;

    static view_type bind(const bool& enabled, storage_type& storage, cell_slot capacity)
    {
        if (!enabled) return {};
        storage.records.reserve(capacity);
        storage.index.reserve(capacity);
        return {storage.records.data(), storage.index.data()};
    }
};

struct adhesion_program
{
    const std::vector<real>& affinities;
    bool overrides, retain;
    bool enabled() const { return !affinities.empty(); }
};

class adhesion_storage
{
    friend struct adhesion_binding;
    device_buffer<real> affinities;
    device_buffer<type_pair_strength> strengths;
    std::shared_ptr<const std::vector<real>> profiles;

  public:
    const real* table() const { return affinities.data(); }
    const type_pair_strength* pairs() const { return strengths.data(); }
    void cache(std::span<const type_pair_strength> table) { strengths.upload(table); }
    const auto& retained() const { return profiles; }
};

struct adhesion_binding
{
    using program_type = adhesion_program;
    using storage_type = adhesion_storage;
    using view_type = resident_adhesion;

    static view_type bind(const program_type& program, storage_type& storage, auto& columns, cell_slot slots)
    {
        if (!program.enabled()) return {};
        storage.affinities.upload(program.affinities);
        if (program.retain) storage.profiles = std::make_shared<const std::vector<real>>(program.affinities);
        return view_type(program.overrides ? columns.template allocate<unsigned int>(slots) : nullptr);
    }
};

struct attachment_limits_binding
{
    using requirements_type = bool;
    using view_type = resident_attachment_limits;
    static view_type bind(const bool& needed, auto& columns, cell_slot slots)
    {
        return view_type(needed ? columns.template allocate<unsigned int>(slots) : nullptr);
    }
};

struct cell_damage_binding
{
    using requirements_type = bool;
    using view_type = resident_cell_damage;
    static view_type bind(const bool& needed, auto& columns, cell_slot slots)
    {
        return view_type(needed ? columns.template allocate<real>(slots) : nullptr);
    }
};

struct interaction_program
{
    std::span<const gpu_interaction_rates> rates;
    bool enabled() const { return !rates.empty(); }
};

struct interaction_rates_storage
{
    device_buffer<gpu_interaction_rates> rates;
};

struct interaction_rates_binding
{
    using program_type = interaction_program;
    using storage_type = interaction_rates_storage;
    using view_type = resident_interaction_rates;
    static view_type bind(const program_type& program, storage_type& storage)
    {
        return view_type(program.enabled() ? storage.rates.upload(program.rates) : nullptr);
    }
};

class arbitration_storage
{
    device_buffer<gpu_interaction_result> proposals;
    device_buffer<unsigned long long> winners;
    device_buffer<std::uint64_t> input, ordered;
    bool rules_change_attacks{};
    interaction_mode strategy = interaction_mode::ordered;

  public:
    using host_lifetime = population_workspace;
    void distribute(auto spread) { spread(proposals, winners, input, ordered); }

    void reserve(cell_slot capacity, const interaction_requirements& plan, bool rule_driven)
    {
        strategy = classify_interactions(plan);
        rules_change_attacks = rule_driven;
        const bool batched = strategy == interaction_mode::batched_attacks;
        proposals.reserve(capacity);
        if (!batched) winners.reserve(capacity);
        const auto keys_per_slot = batched ? 1 : 2 * sizeof(cell_slot) / sizeof(gpu_cell_id);
        input.reserve(static_cast<std::size_t>(capacity) * keys_per_slot);
        ordered.reserve(capacity);
    }

    void reset()
    {
        if (winners.data()) fill_bytes(winners.data(), 0xff, winners.capacity() * sizeof(unsigned long long));
    }

    bool rule_driven() const { return rules_change_attacks; }
    interaction_mode mode() const { return strategy; }
    auto* events() const { return proposals.data(); }
    auto* claims() const { return winners.data(); }
    auto* keys() const { return input.data(); }
    auto* ordered_keys() const { return ordered.data(); }
    // After sorting, proposals can reuse the input keys for pending slots.
    cell_slot* pending_slots() const { return reinterpret_cast<cell_slot*>(keys()); }
};
}
