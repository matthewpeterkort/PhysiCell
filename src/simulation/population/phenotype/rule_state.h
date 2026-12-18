#pragma once

#include "simulation/rule_program.h"

#include <span>

namespace BioFVM
{
struct rule_contact_observation
{
    unsigned int* counts;
    const unsigned int* by_type;
    unsigned int live, dead, apoptotic, necrotic;

    KOKKOS_FUNCTION void add(unsigned int type, bool is_dead, bool is_apoptotic) const
    {
        const auto type_column = by_type[type];
        if (type_column != no_rule_column)
            ++counts[type_column];
        const auto liveness_column = is_dead ? dead : live;
        if (liveness_column != no_rule_column)
            ++counts[liveness_column];
        if (is_dead)
        {
            const auto category = is_apoptotic ? apoptotic : necrotic;
            if (category != no_rule_column)
                ++counts[category];
        }
    }
};

struct resident_rule_state
{
    real* rates;
    unsigned int* contacts;
    const unsigned int* contact_by_type;
    unsigned int rate_width, contact_width, live_contact, dead_contact, apoptotic_contact, necrotic_contact;

    bool observes_contacts() const { return contact_width != 0; }

    KOKKOS_FUNCTION real* rates_at(cell_slot slot) const
    {
        return rates + static_cast<std::size_t>(slot) * rate_width;
    }

    KOKKOS_FUNCTION unsigned int* contacts_at(cell_slot slot) const
    {
        return contacts + static_cast<std::size_t>(slot) * contact_width;
    }

    KOKKOS_FUNCTION void clear_contacts(cell_slot slot) const
    {
        for (unsigned int i = 0; i < contact_width; ++i)
            contacts_at(slot)[i] = 0;
    }

    KOKKOS_FUNCTION rule_contact_observation observe(cell_slot slot) const
    {
        clear_contacts(slot);
        return {contacts_at(slot), contact_by_type, live_contact, dead_contact, apoptotic_contact, necrotic_contact};
    }

    KOKKOS_FUNCTION void change_type(cell_slot slot) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            rates_at(slot)[i] = no_rule_result;
    }

    KOKKOS_FUNCTION void seed(cell_slot slot) const
    {
        change_type(slot);
        clear_contacts(slot);
    }

    KOKKOS_FUNCTION void inherit(cell_slot parent, cell_slot daughter) const
    {
        copy_rates(parent, daughter);
        clear_contacts(daughter);
    }

    KOKKOS_FUNCTION void relocate(cell_slot from, cell_slot to) const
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
    KOKKOS_FUNCTION void copy_rates(cell_slot from, cell_slot to) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            rates_at(to)[i] = rates_at(from)[i];
    }
};
} // namespace BioFVM
