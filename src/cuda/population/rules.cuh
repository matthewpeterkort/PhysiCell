#pragma once

#include "columns.cuh"

namespace BioFVM
{
struct resident_signal_reader
{
    const resident_view& view;
    const real* density;
    unsigned int voxels;
    unsigned int voxel;
    cell_slot slot;

    __host__ __device__ real operator()(const gpu_rule_signal& input) const
    {
        switch (input.source)
        {
        case gpu_rule_input::substrate:
            return density[static_cast<std::size_t>(input.index) * voxels + voxel];
        case gpu_rule_input::pressure: return view.pressure[slot];
        case gpu_rule_input::damage: return view.damage[slot];
        case gpu_rule_input::dead: return view.cells[slot].death >= 0 ? real(1) : real(0);
        case gpu_rule_input::contact:
            return real(view.rule_contact_counts[static_cast<std::size_t>(slot) * view.rule_contact_width + input.index]);
        }
        return 0;
    }
};

// Attack and transformation rates are updated at phenotype time and retain
// their values until the next evaluation or a type change.
static __host__ __device__ real resident_rule_rate(const resident_view& view, cell_slot slot,
                                          resident_behavior behavior, unsigned int index, real base)
{
    if (view.rule_rate_width)
    {
        const auto& type = view.types[view.cells[slot].type];
        const auto* rates = view.rule_rates + static_cast<std::size_t>(slot) * view.rule_rate_width;
        for (auto i = type.first_rule; i < type.last_rule; ++i)
        {
            const auto& rule = view.rules[i];
            if (rule.target == behavior && rule.index == index && rates[rule.rate_column] != no_rule_result)
                base = rates[rule.rate_column];
        }
    }
    return base;
}

struct resident_transformation_rates
{
    const resident_view& view;
    cell_slot slot;
    unsigned int first_rate;

    __host__ __device__ real operator()(unsigned int rate) const
    {
        return resident_rule_rate(view, slot, resident_behavior::transformation,
                                  rate - first_rate, view.transformations[rate]);
    }
};

template<bool sorted>
struct resident_rule_contacts
{
    const resident_view& view;
    cell_slot slot;
    const cell_slot* sorted_slots;

    __host__ __device__ void operator()(cell_slot other, unsigned int) const
    {
        if (!view.rule_contact_width)
            return;
        const auto& neighbor = view.cells[sorted ? sorted_slots[other] : other];
        auto* counts = view.rule_contact_counts + static_cast<std::size_t>(slot) * view.rule_contact_width;
        for (unsigned int i = 0; i < view.rule_contact_width; ++i)
        {
            const auto& contact = view.rule_contacts[i];
            switch (contact.kind)
            {
            case contact_kind::cell_type: counts[i] += neighbor.type == contact.type; break;
            case contact_kind::live: counts[i] += neighbor.death < 0; break;
            case contact_kind::dead: counts[i] += neighbor.death >= 0; break;
            }
        }
    }
};
} // namespace BioFVM
