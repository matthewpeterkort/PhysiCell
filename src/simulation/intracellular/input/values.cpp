#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/device/index.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace PhysiCell::chemistry_input
{
void keys(Config_Node node, std::initializer_list<std::string_view> allowed)
{
    for (const auto& [key, value] : node.members())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("Unknown intracellular chemistry key: " + key);
}

double number(Config_Node node, const char* key, double default_value)
{
    const auto x = node.get(key).as_double(default_value);
    if (!std::isfinite(x) || x < 0 || x > BioFVM::largest_real ||
        (x && !std::isnormal(static_cast<BioFVM::real>(x))))
        throw std::invalid_argument(std::string("Invalid intracellular chemistry value for ") + key);
    return x;
}

unsigned int integer(Config_Node node, const char* key, unsigned int fallback, unsigned int maximum)
{
    const auto x = number(node, key, fallback);
    if (x > maximum || std::floor(x) != x)
        throw std::invalid_argument(std::string("Invalid intracellular chemistry integer for ") + key);
    return static_cast<unsigned int>(x);
}

std::string name(Config_Node node, const char* key)
{
    const std::string_view value = node.require(key).as_string();
    if (value.empty())
        throw std::invalid_argument(std::string("Missing intracellular chemistry name for ") + key);
    return std::string(value);
}

Chemical_Terms terms(Config_Node node)
{
    Chemical_Terms result;
    for (const auto& [key, item] : node.members())
    {
        const auto coefficient = item.as_double();
        if (key.empty() || !std::isfinite(coefficient) || coefficient <= 0 ||
            coefficient > BioFVM::largest_real || !std::isnormal(static_cast<BioFVM::real>(coefficient)))
            throw std::invalid_argument("Invalid intracellular stoichiometry or inventory weight");
        result.emplace_back(key, coefficient);
    }
    return result;
}

double required_rate(Config_Node node, const char* key)
{
    node.require(key);
    return number(node, key);
}
}
