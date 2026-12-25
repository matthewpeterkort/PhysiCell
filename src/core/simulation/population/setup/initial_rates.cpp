#include "simulation/population/setup/initial_rates.h"
#include "simulation/population/setup_data.h"
#include "simulation/cell/model/signal_behavior.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

using namespace BioFVM;

namespace PhysiCell
{
rule_target interaction_target(const Behavior_Descriptor& behavior)
{
    switch (behavior.kind)
    {
    case Behavior_Kind::attack: return {resident_behavior::attack, behavior.target};
    case Behavior_Kind::immunogenicity: return {resident_behavior::immunogenicity, behavior.target};
    case Behavior_Kind::attack_damage: return {resident_behavior::attack_damage, 0};
    case Behavior_Kind::attack_duration: return {resident_behavior::attack_duration, 0};
    default: throw std::logic_error("Expected an interaction rate");
    }
}

void enable_variable_attacks(Population_Setup& initial)
{
    initial.interactions_enabled = true;
    initial.attacks_enabled = true;
    initial.rule_program.changes_attack_rates = true;
}

void Initial_Rates::set(Population_Setup& initial, std::size_t slot, rule_target target, real value, real base)
{
    if (value == base && columns.empty())
        return;
    const auto type = initial.imports.types[slot];
    auto& program = initial.rule_program;
    auto& [offsets, bindings] = program.rates;
    const auto first = bindings.begin() + offsets[type];
    const auto last = bindings.begin() + offsets[type + 1];
    const auto key = target.key();
    const auto binding = std::lower_bound(first, last, key,
        [](const rule_rate_binding& entry, unsigned int k) { return entry.key < k; });
    unsigned int column;
    if (binding != last && binding->key == key)
        column = binding->column;
    else
    {
        if (value == base)
            return;
        // Preserve compiled rule columns. Different types can reuse a column.
        column = offsets[type + 1] - offsets[type];
        bindings.insert(binding, {key, column});
        for (std::size_t i = type + 1; i < offsets.size(); ++i)
            ++offsets[i];
        program.rate_width = std::max(program.rate_width, column + 1);
        if (target.behavior == resident_behavior::attack)
            enable_variable_attacks(initial);
    }
    if (columns.size() <= column)
        columns.resize(column + 1);
    auto& values = columns[column];
    if (values.size() <= slot)
        values.resize(slot + 1, no_rule_result);
    values[slot] = value == base ? no_rule_result : value;
}

void Initial_Rates::pack(Population_Setup& initial)
{
    if (columns.empty())
        return;
    const auto rows = initial.imports.size();
    const auto width = initial.rule_program.rate_width;
    auto& rates = initial.initial_rates;
    if (width == 1)
    {
        rates = std::move(columns.front());
        rates.resize(rows, no_rule_result);
        return;
    }
    if (rows > rates.max_size() / width)
        throw std::length_error("Initial rate table exceeds the addressable range");
    rates.assign(rows * width, no_rule_result);
    for (std::size_t column = 0; column < columns.size(); ++column)
        for (std::size_t slot = 0; slot < columns[column].size(); ++slot)
            rates[slot * width + column] = columns[column][slot];
    columns.clear();
}
}
