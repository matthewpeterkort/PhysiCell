#pragma once

#include "io/input/yaml_config.h"
#include "physicell_api/expression_generated.h"

#include <string>

namespace PhysiCell::flatbuffers_config
{
physicell_api::TranslationActivityT translation_activity(Config_Node node, const std::string& protein);
physicell_api::CountedProteinT counted_protein(Config_Node node);

std::string to_yaml(const physicell_api::TranslationActivityT& activity);
std::string to_yaml(const physicell_api::CountedProteinT& counting);
}
