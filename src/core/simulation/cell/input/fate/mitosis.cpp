#include "io/input/model_fields.h"
#include "physicell_api/chemistry_generated.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/intracellular/records/index.h"

#include <stdexcept>
#include <string>

namespace PhysiCell::chemistry_input
{
Mitotic_Progression_Config read_mitosis(const physicell_api::MitosisT& item)
{
    Mitotic_Progression_Config result;
    required(item.phase, "phase");
    result.phase = integer(item.phase, "phase", 0, 255);
    result.reference_units = integer(item.reference_units, "reference_units", 0, 1U << 23);
    if (!result.reference_units)
        throw std::invalid_argument("Mitosis requires a positive reference_units count");
    const auto probability = [](std::optional<double> input, const char* key) {
        const auto value = required_rate(input, key);
        if (value > 1) throw std::invalid_argument(std::string("Invalid mitotic probability ") + key);
        return value;
    };
    result.attachment_per_min = required_rate(item.attachment_per_min, "attachment_per_min");
    result.detachment_per_min = required_rate(item.detachment_per_min, "detachment_per_min");
    result.merotelic_probability = probability(item.merotelic_probability, "merotelic_probability");
    result.correction_per_min = required_rate(item.correction_per_min, "correction_per_min");
    result.nondisjunction_probability = probability(item.nondisjunction_probability, "nondisjunction_probability");
    result.daughter_gain_probability = probability(item.daughter_gain_probability, "daughter_gain_probability");
    result.cytokinesis_failure_probability = probability(item.cytokinesis_failure_probability, "cytokinesis_failure_probability");
    result.attachment_regulators = read_regulators(item.attachment_regulators);
    result.merotely_regulators = read_regulators(item.merotely_regulators);
    result.correction_regulators = read_regulators(item.correction_regulators);
    result.failure_regulators = read_regulators(item.failure_regulators);
    if (const auto& slip = item.slippage)
    {
        result.cyclin = name(slip->cyclin, "cyclin");
        result.slip_below_mM = required_rate(slip->below_mM, "below_mM");
        if (result.slip_below_mM == 0)
            throw std::invalid_argument("Slippage needs a positive cyclin threshold");
    }
    return result;
}
}
