#include "io/input/protobuf_config.h"
#include "simulation/intracellular/input/read.h"
#include "simulation/primitives/quantities/molecules.h"

#include <stdexcept>
#include <string_view>
#include <vector>

namespace PhysiCell::chemistry_input
{
using physicell::config::v1::CountedProtein;
using physicell::config::v1::TranslationActivity;

namespace
{
template<class Message>
const auto& field_names()
{
    static const auto names = [] {
        std::vector<std::string_view> result;
        const auto* descriptor = Message::descriptor();
        for (int i = 0; i < descriptor->field_count(); ++i)
            result.emplace_back(descriptor->field(i)->name());
        return result;
    }();
    return names;
}
}

TranslationActivity read_translation_activity(Config_Node node, const std::string& protein)
{
    node.check_keys(field_names<TranslationActivity>(), "translation activity");
    TranslationActivity activity;
    if (node.get("on_rate_per_min"))
        activity.set_on_rate_per_min(number(node, "on_rate_per_min"));
    if (node.get("off_rate_per_min"))
        activity.set_off_rate_per_min(number(node, "off_rate_per_min"));

    const auto initial = name(node, "initial");
    const auto daughter = name(node, "daughter");
    if (initial == "on")
        activity.set_initial(TranslationActivity::INITIAL_ON);
    else if (initial == "off")
        activity.set_initial(TranslationActivity::INITIAL_OFF);
    else if (initial == "stationary")
        activity.set_initial(TranslationActivity::INITIAL_STATIONARY);
    if (daughter == "inherit")
        activity.set_daughter(TranslationActivity::DAUGHTER_INHERIT);
    else if (daughter == "stationary")
        activity.set_daughter(TranslationActivity::DAUGHTER_STATIONARY);

    if (!activity.has_initial() || !activity.has_daughter() ||
        !activity.has_on_rate_per_min() || !activity.has_off_rate_per_min() ||
        activity.on_rate_per_min() <= 0 || activity.off_rate_per_min() <= 0)
        throw std::invalid_argument("Invalid translation_activity settings for " + protein);
    return activity;
}

CountedProtein read_counted_protein(Config_Node node)
{
    node.check_keys(field_names<CountedProtein>(), "counted protein");
    node.require("initial_molecules");
    CountedProtein counted;
    counted.set_initial_molecules(integer(node, "initial_molecules", 0, BioFVM::primitives::maximum_counted_molecules));
    return counted;
}
}
