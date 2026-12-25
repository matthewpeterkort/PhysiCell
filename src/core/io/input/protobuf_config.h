#pragma once

#include "io/input/yaml_config.h"
#include "physicell_api/expression.pb.h"

#include <string>

namespace PhysiCell
{
std::string config_yaml(const google::protobuf::Message& message);
// The returned view borrows both the original YAML (order, spelling, source
// locations) and the decoded message (typed host values).
Config_Node read_config_message(Config_Node input, google::protobuf::Message& output);
}

namespace PhysiCell::chemistry_input
{
physicell::config::v1::TranslationActivity read_translation_activity(Config_Node node, const std::string& protein);
physicell::config::v1::CountedProtein read_counted_protein(Config_Node node);
}
