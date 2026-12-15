#pragma once

#include "cell.h"
#include "cell/rules.cuh"

#include <memory>
#include <vector>

namespace BioFVM
{
enum class resident_behavior : unsigned char { secretion, migration_speed, death_rate, cycle_entry, attack, transformation };

struct rule_target
{
    resident_behavior behavior;
    unsigned int index;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    unsigned int key() const
    {
        return (static_cast<unsigned int>(behavior) << 16) | index;
    }
};

struct resident_rule
{
    gpu_rule rule;
    rule_target target;
    unsigned int rate_column = 0;
};

inline constexpr auto no_rule_column = ~0u;

struct contact_layout
{
    std::vector<unsigned int> by_type;
    unsigned int live = no_rule_column;
    unsigned int dead = no_rule_column;
    unsigned int width = 0;
};

struct rule_rate_binding
{
    unsigned int key, column;
};

// Rows contain only the mutable rules for that source type. Equal keys
// retain evaluation order, including rules that use aliases for a target.
struct rule_rate_index
{
    const unsigned int* offsets;
    const rule_rate_binding* bindings;

    template<class Rate>
#if defined(__CUDACC__)
    __host__ __device__
#endif
    Rate resolve(unsigned int type, rule_target target, const real* values, Rate base) const
    {
        const auto key = target.key();
        const auto end = offsets[type + 1];
        auto first = offsets[type];
        auto last = end;
        while (first < last)
        {
            const auto middle = first + (last - first) / 2;
            if (bindings[middle].key < key)
                first = middle + 1;
            else
                last = middle;
        }
        for (; first < end && bindings[first].key == key; ++first)
        {
            const auto rate = values[bindings[first].column];
            if (rate != no_rule_result)
                base = rate;
        }
        return base;
    }
};

struct rule_rate_layout
{
    std::vector<unsigned int> offsets;
    std::vector<rule_rate_binding> bindings;

    rule_rate_index view() const
    {
        return {bindings.empty() ? nullptr : offsets.data(), bindings.data()};
    }
};

struct resident_rule_program
{
    std::vector<resident_rule> rules;
    std::vector<gpu_rule_signal> signals;
    contact_layout contacts;
    rule_rate_layout rates;
    unsigned int rate_width = 0;
    bool changes_attack_rates = false;
};

struct resident_rule_program_view
{
    const resident_rule* rules;
    const gpu_rule_signal* signals;
    rule_rate_index rates;
};

struct snapshot_rule_rates
{
    std::shared_ptr<const rule_rate_layout> layout;
    std::vector<real> values;
    unsigned int width = 0;

    double resolve(std::size_t slot, unsigned int type, rule_target target, double base) const
    {
        return layout ? layout->view().resolve(type, target, values.data() + slot * width, base) : base;
    }
};

static_assert(sizeof(resident_rule) == (sizeof(real) == 4 ? 32 : 48));
} // namespace BioFVM
