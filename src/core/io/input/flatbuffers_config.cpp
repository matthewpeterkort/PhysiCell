#include "io/input/flatbuffers_config.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/primitives/quantities/molecules.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace PhysiCell::flatbuffers_config
{
namespace
{
bool valid_activity(const physicell_api::TranslationActivityT& activity)
{
    const auto positive = [](const auto& rate) { return rate && *rate > 0 && std::isfinite(*rate); };
    return positive(activity.on_rate_per_min) && positive(activity.off_rate_per_min) &&
           (activity.initial == "on" || activity.initial == "off" || activity.initial == "stationary") &&
           (activity.daughter == "inherit" || activity.daughter == "stationary");
}
}

physicell_api::TranslationActivityT translation_activity(Config_Node node, const std::string& protein)
{
    node.check_keys(physicell_api::TranslationActivity::Traits::field_names, "translation activity");
    physicell_api::TranslationActivityT activity;
    if (node.get("on_rate_per_min"))
        activity.on_rate_per_min = chemistry_input::number(node, "on_rate_per_min");
    if (node.get("off_rate_per_min"))
        activity.off_rate_per_min = chemistry_input::number(node, "off_rate_per_min");
    activity.initial = chemistry_input::name(node, "initial");
    activity.daughter = chemistry_input::name(node, "daughter");
    if (!valid_activity(activity))
        throw std::invalid_argument("Invalid translation_activity settings for " + protein);
    return activity;
}

physicell_api::CountedProteinT counted_protein(Config_Node node)
{
    node.check_keys(physicell_api::CountedProtein::Traits::field_names, "counted protein");
    node.require("initial_molecules");
    physicell_api::CountedProteinT counting;
    counting.initial_molecules = chemistry_input::integer(node, "initial_molecules", 0,
                                                         BioFVM::primitives::maximum_counted_molecules);
    return counting;
}

std::string to_yaml(const physicell_api::TranslationActivityT& activity)
{
    if (!valid_activity(activity))
        throw std::invalid_argument("Invalid translation_activity settings");
    std::ostringstream yaml;
    yaml.imbue(std::locale::classic());
    yaml << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10 - 1)
         << "on_rate_per_min: " << *activity.on_rate_per_min
         << "\noff_rate_per_min: " << *activity.off_rate_per_min
         << "\ninitial: '" << activity.initial << "'\ndaughter: '" << activity.daughter << "'\n";
    return yaml.str();
}

std::string to_yaml(const physicell_api::CountedProteinT& counting)
{
    if (!counting.initial_molecules || *counting.initial_molecules > BioFVM::primitives::maximum_counted_molecules)
        throw std::invalid_argument("Invalid counted protein initial_molecules");
    return "initial_molecules: " + std::to_string(*counting.initial_molecules) + "\n";
}
}
