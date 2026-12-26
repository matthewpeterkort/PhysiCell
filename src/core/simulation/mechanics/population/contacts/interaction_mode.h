#pragma once

#include "simulation/population_records.h"

#include <algorithm>
#include <span>

namespace BioFVM
{
enum class interaction_mode { ordered, independent, batched_attacks };

struct interaction_requirements
{
    std::span<const resident_type> types;
    std::span<const gpu_interaction_rates> interaction_rates;
    unsigned int spring_degree;
    bool attacks_enabled, changes_consumption;
};

inline bool attack_only_interactions(const interaction_requirements& initial)
{
    return initial.attacks_enabled &&
        std::none_of(initial.types.begin(), initial.types.end(), [](const resident_type& type) {
            return type.dead_phagocytosis[0] != 0 || type.dead_phagocytosis[1] != 0;
        }) &&
        std::none_of(initial.interaction_rates.begin(), initial.interaction_rates.end(), [](const auto& rate) {
            return rate.phagocytosis != 0 || rate.fusion != 0;
        });
}

inline bool independent_interaction_types(const interaction_requirements& initial)
{
    if (initial.spring_degree || initial.attacks_enabled)
        return false;

    // No live target may also act in this pass. Dead targets cannot act.
    const auto types = initial.types.size();
    std::vector<bool> actors(types), targets(types);
    for (std::size_t source = 0; source < types; ++source)
    {
        const auto& type = initial.types[source];
        actors[source] = type.dead_phagocytosis[0] != 0.0 || type.dead_phagocytosis[1] != 0.0;
        for (std::size_t target = 0; target < types; ++target)
        {
            const auto& rates = initial.interaction_rates[source * types + target];
            if (rates.phagocytosis != 0.0 || rates.fusion != 0.0)
            {
                actors[source] = true;
                targets[target] = true;
            }
        }
    }
    for (std::size_t type = 0; type < types; ++type)
        if (actors[type] && targets[type])
            return false;
    return true;
}

inline interaction_mode classify_interactions(const interaction_requirements& initial)
{
    if (initial.changes_consumption)
        return interaction_mode::ordered;
    if (attack_only_interactions(initial))
        return interaction_mode::batched_attacks;
    return independent_interaction_types(initial) ? interaction_mode::independent : interaction_mode::ordered;
}
}
