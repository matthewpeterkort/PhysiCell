#pragma once

#include "../rule_program.h"

#include <span>

namespace BioFVM
{
struct rule_contact_observation
{
    unsigned int* counts;
    const unsigned int* by_type;
    unsigned int live, dead;

    __host__ __device__ void add(unsigned int type, bool is_dead) const
    {
        const auto type_column = by_type[type];
        if (type_column != no_rule_column)
            ++counts[type_column];
        const auto liveness_column = is_dead ? dead : live;
        if (liveness_column != no_rule_column)
            ++counts[liveness_column];
    }
};

struct resident_rule_state
{
    real* rates;
    unsigned int* contacts;
    const unsigned int* contact_by_type;
    unsigned int rate_width, contact_width, live_contact, dead_contact;

    bool observes_contacts() const { return contact_width != 0; }

    __host__ __device__ real* rates_at(cell_slot slot) const
    {
        return rates + static_cast<std::size_t>(slot) * rate_width;
    }

    __host__ __device__ unsigned int* contacts_at(cell_slot slot) const
    {
        return contacts + static_cast<std::size_t>(slot) * contact_width;
    }

    __device__ void clear_contacts(cell_slot slot) const
    {
        for (unsigned int i = 0; i < contact_width; ++i)
            contacts_at(slot)[i] = 0;
    }

    __device__ rule_contact_observation observe(cell_slot slot) const
    {
        clear_contacts(slot);
        return {contacts_at(slot), contact_by_type, live_contact, dead_contact};
    }

    __device__ void change_type(cell_slot slot) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            rates_at(slot)[i] = no_rule_result;
    }

    __device__ void seed(cell_slot slot) const
    {
        change_type(slot);
        clear_contacts(slot);
    }

    __device__ void inherit(cell_slot parent, cell_slot daughter) const
    {
        copy_rates(parent, daughter);
        clear_contacts(daughter);
    }

    __device__ void relocate(cell_slot from, cell_slot to) const
    {
        copy_rates(from, to);
        for (unsigned int i = 0; i < contact_width; ++i)
            contacts_at(to)[i] = contacts_at(from)[i];
    }

    std::span<const real> saved_rates(cell_slot rows) const
    {
        return {rates, static_cast<std::size_t>(rows) * rate_width};
    }

    template<class Stream>
    void checkpoint(Stream& stream, cell_slot rows) const
    {
        if (rate_width)
            stream.column(rates, static_cast<std::size_t>(rows) * rate_width);
        if (contact_width)
            stream.column(contacts, static_cast<std::size_t>(rows) * contact_width);
    }

private:
    __device__ void copy_rates(cell_slot from, cell_slot to) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            rates_at(to)[i] = rates_at(from)[i];
    }
};
} // namespace BioFVM
