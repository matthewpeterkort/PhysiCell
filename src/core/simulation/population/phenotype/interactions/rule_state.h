#pragma once

#include "simulation/rule_program.h"

#include <span>
#include <stdexcept>

namespace BioFVM
{
class rule_contact_observation
{
    friend class resident_rule_state;
    unsigned int* counts;
    const unsigned int* by_type;
    unsigned int live, dead, apoptotic, necrotic;

  public:
    PC_HOST_DEVICE bool enabled() const { return counts != nullptr; }

    PC_HOST_DEVICE void add(unsigned int type, bool is_dead, bool is_apoptotic) const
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

class resident_rule_state
{
    template<template<class> class> friend struct rule_state_binding;
    real* rates{};
    unsigned int* contacts{};
    const unsigned int* contact_by_type{};
    unsigned int rate_width{}, contact_width{}, live_contact{}, dead_contact{}, apoptotic_contact{}, necrotic_contact{};

    PC_HOST_DEVICE real* mutable_rates(cell_slot slot) const
    {
        return rates + static_cast<std::size_t>(slot) * rate_width;
    }

    PC_HOST_DEVICE unsigned int* contacts_at(cell_slot slot) const
    {
        return contacts + static_cast<std::size_t>(slot) * contact_width;
    }

    PC_HOST_DEVICE void clear_contacts(cell_slot slot) const
    {
        for (unsigned int i = 0; i < contact_width; ++i)
            contacts_at(slot)[i] = 0;
    }

  public:
    using snapshot_type = snapshot_rule_rates;
    PC_HOST_DEVICE bool enabled() const { return rate_width || contact_width; }
    PC_HOST_DEVICE bool observes_contacts() const { return contact_width != 0; }
    unsigned int width() const { return rate_width; }

    rule_rate_rows pair_rates(const resident_rule_program_view& program) const
    {
        return program.changes_pair_strengths ? rule_rate_rows{program.rates, rates, rate_width} : rule_rate_rows{};
    }

    PC_HOST_DEVICE const real* rates_at(cell_slot slot) const
    {
        return rate_width ? mutable_rates(slot) : nullptr;
    }

    PC_HOST_DEVICE void apply(cell_slot slot, unsigned int column, real result) const
    {
        mutable_rates(slot)[column] = result;
    }

    PC_HOST_DEVICE void stop_exchange(cell_slot slot, const resident_rule& rule) const
    {
        if (rule.target.behavior == resident_behavior::uptake)
        {
            auto& rate = mutable_rates(slot)[rule.rate_column];
            if (rate != no_rule_result) rate *= real(0.10);
        }
        else if (rule.target.behavior == resident_behavior::export_rate)
            apply(slot, rule.rate_column, 0);
    }

    PC_HOST_DEVICE unsigned int contact(cell_slot slot, unsigned int column) const
    {
        return contacts_at(slot)[column];
    }

    PC_HOST_DEVICE rule_contact_observation observe(cell_slot slot) const
    {
        if (!observes_contacts()) return {};
        clear_contacts(slot);
        rule_contact_observation observation{};
        observation.counts = contacts_at(slot);
        observation.by_type = contact_by_type;
        observation.live = live_contact;
        observation.dead = dead_contact;
        observation.apoptotic = apoptotic_contact;
        observation.necrotic = necrotic_contact;
        return observation;
    }

    PC_HOST_DEVICE void change_type(cell_slot slot) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            mutable_rates(slot)[i] = no_rule_result;
    }

    PC_HOST_DEVICE void seed(cell_slot slot) const
    {
        change_type(slot);
        clear_contacts(slot);
    }

    PC_HOST_DEVICE void inherit(cell_slot parent, cell_slot daughter) const
    {
        copy_rates(parent, daughter);
        clear_contacts(daughter);
    }

    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const
    {
        copy_rates(from, to);
        for (unsigned int i = 0; i < contact_width; ++i)
            contacts_at(to)[i] = contacts_at(from)[i];
    }

    template<class Upload>
    void overlay(std::span<const real> input, cell_slot rows, Upload upload) const
    {
        if (input.empty()) return;
        if (input.size() != static_cast<std::size_t>(rows) * rate_width)
            throw std::invalid_argument("Rule rates do not match the initial population");
        upload(rates, input.data(), input.size_bytes());
    }

    template<class Download>
    void capture(snapshot_type& output, cell_slot rows, const std::shared_ptr<const rule_rate_layout>& layout,
                 Download download) const
    {
        if (!layout || !rows)
        {
            output = {};
            return;
        }
        output.layout = layout;
        output.width = rate_width;
        output.values.resize(static_cast<std::size_t>(rows) * rate_width);
        download(output.values.data(), rates, output.values.size() * sizeof(real));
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
    PC_HOST_DEVICE void copy_rates(cell_slot from, cell_slot to) const
    {
        for (unsigned int i = 0; i < rate_width; ++i)
            mutable_rates(to)[i] = rates_at(from)[i];
    }
};
} // namespace BioFVM
