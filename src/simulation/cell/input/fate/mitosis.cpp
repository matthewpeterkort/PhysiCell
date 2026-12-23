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
Mitotic_Progression_Config read_mitosis(Config_Node item)
{
    keys(item, {"phase", "reference_units", "attachment_per_min", "detachment_per_min",
                "merotelic_probability", "correction_per_min", "nondisjunction_probability",
                "daughter_gain_probability", "cytokinesis_failure_probability", "slippage",
                "attachment_regulators", "merotely_regulators", "correction_regulators", "failure_regulators"});
    Mitotic_Progression_Config result;
    item.require("phase");
    result.phase = integer(item, "phase", 0, 255);
    result.reference_units = integer(item, "reference_units", 0, 1U << 23);
    if (!result.reference_units)
        throw std::invalid_argument("Mitosis requires a positive reference_units count");
    const auto probability = [&](const char* key) {
        const auto value = required_rate(item, key);
        if (value > 1) throw std::invalid_argument(std::string("Invalid mitotic probability ") + key);
        return value;
    };
    result.attachment_per_min = required_rate(item, "attachment_per_min");
    result.detachment_per_min = required_rate(item, "detachment_per_min");
    result.merotelic_probability = probability("merotelic_probability");
    result.correction_per_min = required_rate(item, "correction_per_min");
    result.nondisjunction_probability = probability("nondisjunction_probability");
    result.daughter_gain_probability = probability("daughter_gain_probability");
    result.cytokinesis_failure_probability = probability("cytokinesis_failure_probability");
    result.attachment_regulators = read_regulators(item.get("attachment_regulators"));
    result.merotely_regulators = read_regulators(item.get("merotely_regulators"));
    result.correction_regulators = read_regulators(item.get("correction_regulators"));
    result.failure_regulators = read_regulators(item.get("failure_regulators"));
    if (const auto slip = item.get("slippage"))
    {
        keys(slip, {"cyclin", "below_mM"});
        result.cyclin = name(slip, "cyclin");
        result.slip_below_mM = required_rate(slip, "below_mM");
        if (result.slip_below_mM == 0)
            throw std::invalid_argument("Slippage needs a positive cyclin threshold");
    }
    return result;
}
}
