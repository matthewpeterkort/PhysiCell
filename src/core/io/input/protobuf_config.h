#pragma once

#include "io/input/yaml_config.h"
#include "physicell_api/expression.pb.h"

#include <string>

namespace PhysiCell::chemistry_input
{
physicell::config::v1::TranslationActivity read_translation_activity(Config_Node node, const std::string& protein);
physicell::config::v1::CountedProtein read_counted_protein(Config_Node node);
}
