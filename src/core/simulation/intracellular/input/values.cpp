#include "io/input/model_fields.h"
#include "physicell_api/common_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace PhysiCell::chemistry_input
{
double number(std::optional<double> node, const char* key, double default_value)
{
    const auto x = node.value_or(default_value);
    if (!std::isfinite(x) || x < 0 || x > BioFVM::largest_real ||
        (x && !std::isnormal(static_cast<BioFVM::real>(x))))
        throw std::invalid_argument(std::string("Invalid intracellular chemistry value for ") + key);
    return x;
}

unsigned int integer(std::optional<std::int64_t> node, const char* key, unsigned int fallback, unsigned int maximum)
{
    const auto x = node.value_or(fallback);
    if (x < 0 || x > maximum)
        throw std::invalid_argument(std::string("Invalid intracellular chemistry integer for ") + key);
    return static_cast<unsigned int>(x);
}

std::string name(const std::string& value, const char* key)
{
    if (value.empty())
        throw std::invalid_argument(std::string("Missing intracellular chemistry name for ") + key);
    return value;
}

Chemical_Terms terms(const Model_List<physicell_api::NumberEntryT>& node)
{
    Chemical_Terms result;
    for (const auto& entry : node)
    {
        const auto& key = entry->key;
        const auto coefficient = required(entry->value, "value");
        if (key.empty() || !std::isfinite(coefficient) || coefficient <= 0 ||
            coefficient > BioFVM::largest_real || !std::isnormal(static_cast<BioFVM::real>(coefficient)))
            throw std::invalid_argument("Invalid intracellular stoichiometry or inventory weight");
        result.emplace_back(key, coefficient);
    }
    return result;
}

double required_rate(std::optional<double> node, const char* key)
{
    return number(required(node, key), key);
}
}
