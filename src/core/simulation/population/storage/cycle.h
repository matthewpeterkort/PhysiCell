#pragma once

#include "simulation/population/storage/volume.h"
#include "simulation/contracts/binding.h"
#include "simulation/population/storage/kinematics.h"
#include "simulation/mechanics/population/contacts/parameters.h"
#include "simulation/population/phenotype/cycle/profile_transition.h"

namespace BioFVM
{
struct resident_cell_state : resident_cell_attributes
{
    static constexpr auto role = packed_role::live;

    PC_HOST_DEVICE void enter_phase(unsigned next, real minutes)
    {
        phase = next;
        elapsed = minutes;
    }

    volume_state volume;
    kinematics_state kinematics;
    real elapsed;
};

struct resident_seed
{
    static constexpr auto role = packed_role::seed;
    resident_profile_ids profiles;
    resident_cell_state state;
    volume_seed volume;
    kinematics_seed kinematics;
    real death_rates[resident_death_models];
    adhesion_parameters adhesion;
    damage_seed cell_damage;
};

static_assert(resident_death_models <= std::numeric_limits<std::int8_t>::max());

static_assert(sizeof(resident_volume_profile) == 4 * sizeof(real));
static_assert(sizeof(resident_phenotype_profile) == 4 * sizeof(real));
static_assert(sizeof(volume_state) == 2 * sizeof(real));
static_assert(sizeof(kinematics_state) == 3 * sizeof(real));
static_assert(PackedRow<resident_cell_state, packed_role::live, sizeof(real) == 4 ? 40 : 64>);
static_assert(PackedRow<resident_seed, packed_role::seed, sizeof(real) == 4 ? 152 : 264>);

class resident_cell_rows
{
    resident_cell_state* rows{};

  public:
    resident_cell_rows() = default;
    explicit resident_cell_rows(resident_cell_state* data) : rows(data) {}
    PC_HOST_DEVICE resident_cell_state& operator[](cell_slot slot) const { return rows[slot]; }
    PC_HOST_DEVICE const resident_cell_state* data() const { return rows; }

    PC_HOST_DEVICE resident_cell_state& seed(cell_slot slot, const resident_cell_state& source, gpu_cell_id id) const
    {
        rows[slot] = source;
        rows[slot].id = id;
        return rows[slot];
    }

    PC_HOST_DEVICE resident_cell_state& inherit(cell_slot parent, cell_slot daughter, gpu_cell_id id) const
    {
        auto& child = seed(daughter, rows[parent], id);
        child.remove = false;
        return child;
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { rows[to] = rows[from]; }
    void checkpoint(auto& stream, cell_slot count) const { stream.column(rows, count); }
};

class cycle_profile_rows
{
    friend struct resident_cycle;
    resident_profile_ids* slot_profiles{};

  public:
    void bind(auto& columns, cell_slot capacity)
    {
        slot_profiles = columns.template allocate<resident_profile_ids>(capacity);
    }

  private:
    PC_HOST_DEVICE resident_profile_ids* at(cell_slot slot) const
    {
        return slot_profiles ? slot_profiles + slot : nullptr;
    }

    void checkpoint(auto& stream, cell_slot count) const { stream.column(slot_profiles, count); }

  public:
    bool per_slot() const { return slot_profiles != nullptr; }
};

struct resident_cycle
{
    const resident_type* types{};
    unsigned types_count{};
    const real* transformations{};
    const real* asymmetric_probabilities{};
    const resident_phase* phases{};
    const gpu_cycle_link* links{};
    const resident_phenotype_profile* phenotype_profiles{};
    const resident_profile_ids* phase_profiles{};

    cycle_profile_rows slots;

    PC_HOST_DEVICE bool matches(cell_slot a, cell_slot b) const
    {
        const auto* first = slots.at(a);
        const auto* other = slots.at(b);
        return !first || (first->volume == other->volume && first->phenotype == other->phenotype);
    }

    PC_HOST_DEVICE void enter_death(cell_slot slot, resident_entry entry, const resident_death& death,
                                    const resident_volume& volume) const
    {
        if (auto* ids = slots.at(slot))
            *ids = death_profiles(entry, death, volume.targets(ids->phenotype));
    }

    PC_HOST_DEVICE gpu_cycle_phase current(const resident_cell_state& cell) const
    {
        auto phase = phases[cell.phase].cycle;
        phase.elapsed = cell.elapsed;
        return phase;
    }

    PC_HOST_DEVICE resident_profile_ids profile(cell_slot slot, unsigned phase) const
    {
        const auto* ids = slots.at(slot);
        return ids ? *ids : phase_profiles[phase];
    }

    PC_HOST_DEVICE void seed(cell_slot slot, resident_profile_ids ids) const
    {
        if (auto* row = slots.at(slot)) *row = ids;
    }

    PC_HOST_DEVICE void copy(cell_slot from, cell_slot to) const
    {
        if (auto* row = slots.at(to)) *row = *slots.at(from);
    }

    PC_HOST_DEVICE void change_type(cell_slot slot, resident_cell_state& cell, const resident_type& type) const
    {
        cell.enter_phase(type.live_phase, type.default_elapsed);
        slots.at(slot)->phenotype = type.phenotype_profile;
    }

    void checkpoint(auto& stream, cell_slot count) const { slots.checkpoint(stream, count); }
};

struct cycle_storage
{
    device_buffer<resident_type> types;
    device_buffer<resident_phenotype_profile> phenotype_profiles;
    device_buffer<resident_profile_ids> profiles;
    device_buffer<resident_seed> insertion_seeds;
    device_buffer<real> transformations, asymmetric_probabilities;
    device_buffer<resident_phase> phases;
    device_buffer<gpu_cycle_link> links;

    resident_cycle bind(const auto& initial, std::span<const resident_type> definitions)
    {
        return {types.upload(definitions), static_cast<unsigned>(definitions.size()),
            initial.transformations_enabled ? transformations.upload(initial.transformations) : nullptr,
            initial.asymmetric_enabled ? asymmetric_probabilities.upload(initial.asymmetric_probabilities) : nullptr,
            phases.upload(initial.phases), links.upload(initial.links)};
    }
};

static_assert(DeviceRecord<resident_cycle> && DeviceRecord<resident_cell_rows>);
}
