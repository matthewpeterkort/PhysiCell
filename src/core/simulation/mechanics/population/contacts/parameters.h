#pragma once

#include "simulation/mechanics/contact/records.h"

namespace BioFVM
{
class resident_adhesion
{
    unsigned int* profiles{};

  public:
    using snapshot_type = adhesion_snapshot;
    using seed_type = adhesion_parameters;

    resident_adhesion() = default;
    explicit resident_adhesion(unsigned int* rows) : profiles(rows) {}
    PC_HOST_DEVICE bool enabled() const { return profiles != nullptr; }
    PC_HOST_DEVICE const unsigned int* overrides() const { return profiles; }
    PC_HOST_DEVICE unsigned int profile(cell_slot slot) const { return profiles ? profiles[slot] : 0; }
    PC_HOST_DEVICE void seed(cell_slot slot, seed_type input) const { if (profiles) profiles[slot] = input.affinity_profile; }
    PC_HOST_DEVICE void change_type(cell_slot slot) const { if (profiles) profiles[slot] = 0; }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (profiles) profiles[to] = profiles[from]; }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (profiles) stream.column(profiles, count);
    }

    void capture(snapshot_type& snapshot, const std::shared_ptr<const std::vector<real>>& retained) const
    {
        snapshot.profiles = retained;
    }
};

class resident_attachment_limits
{
    unsigned int* limits{};

  public:
    resident_attachment_limits() = default;
    explicit resident_attachment_limits(unsigned int* rows) : limits(rows) {}
    PC_HOST_DEVICE bool enabled() const { return limits != nullptr; }
    PC_HOST_DEVICE unsigned int base(cell_slot slot, unsigned int fallback) const { return limits ? limits[slot] : fallback; }
    PC_HOST_DEVICE void seed(cell_slot slot, unsigned int limit) const { if (limits) limits[slot] = limit; }
    PC_HOST_DEVICE void change_type(cell_slot slot, unsigned int limit) const { seed(slot, limit); }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (limits) limits[to] = limits[from]; }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (limits) stream.column(limits, count);
    }
};

struct damage_seed
{
    real amount;
};

class resident_cell_damage
{
    real* amounts{};

  public:
    using seed_type = damage_seed;

    resident_cell_damage() = default;
    explicit resident_cell_damage(real* rows) : amounts(rows) {}
    PC_HOST_DEVICE bool enabled() const { return amounts != nullptr; }
    PC_HOST_DEVICE real value(cell_slot slot) const { return amounts ? amounts[slot] : real(0); }
    PC_HOST_DEVICE void update(cell_slot slot, real amount) const { if (amounts) amounts[slot] = amount; }
    PC_HOST_DEVICE void receive(cell_slot slot, real amount) const { amounts[slot] += amount; }
    PC_HOST_DEVICE void seed(cell_slot slot, damage_seed input) const { update(slot, input.amount); }
    PC_HOST_DEVICE void change_type(cell_slot slot, real initial) const { update(slot, initial); }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (amounts) amounts[to] = amounts[from]; }
    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const { relocate(parent, daughter); }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        stream.column(amounts, count);
    }
};

class resident_interaction_rates
{
    const gpu_interaction_rates* rates{};

  public:
    resident_interaction_rates() = default;
    explicit resident_interaction_rates(const gpu_interaction_rates* data) : rates(data) {}
    PC_HOST_DEVICE bool enabled() const { return rates != nullptr; }
    PC_HOST_DEVICE const gpu_interaction_rates& operator[](std::size_t pair) const { return rates[pair]; }
};
}
