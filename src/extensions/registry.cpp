#include "model.h"
#include "registry.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace BioFVM::extensions
{
void Requirements::write_secretion(unsigned int substrate)
{
    if (std::find(secretion.begin(), secretion.end(), substrate) != secretion.end())
        throw std::invalid_argument("Two extensions write the same secretion rate");
    secretion.push_back(substrate);
}

void Requirements::write_death_rate(unsigned int model)
{
    if (death_rates.at(model))
        throw std::invalid_argument("Two extensions write the same death rate");
    death_rates[model] = can_die[model] = true;
}

void Requirements::own_contacts(unsigned int default_degree)
{
    if (spring_degree || !default_degree)
        throw std::invalid_argument("Ordered contacts require one owner with a positive spring degree");
    spring_degree = default_degree;
}

template<class Model>
static bool select(std::optional<Model>& entry, std::string_view name, const Inputs& inputs, Requirements& needs)
{
    if (name != Model::name)
        return false;
    entry.emplace(Model::configure(inputs, needs));
    return true;
}

Plan configure(const Inputs& inputs)
{
    const auto requested = inputs.settings.members();
    if (requested.empty())
        return {};
    auto configuration = std::make_shared<Configuration>();
    Requirements needs;
    for (const auto& [name, node] : requested)
    {
        const bool found = std::apply([&](auto&... entries) {
            return (select(entries, name, {node, inputs.definitions, inputs.field}, needs) || ...);
        }, configuration->entries);
        if (!found)
            throw std::invalid_argument("Unknown or unavailable model extension: " + name);
    }
    return {std::move(configuration), std::move(needs)};
}
}
