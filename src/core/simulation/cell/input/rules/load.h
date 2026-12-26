#pragma once

#include <filesystem>
#include <functional>

#include "io/input/model_fields.h"

namespace physicell_api { struct RuleT; struct RuleFileT; }

namespace PhysiCell
{

class Cell_Definitions;
class Signal_Behavior;

void setup_cell_rules(
    const Model_List<physicell_api::RuleT>& rules, const Model_List<physicell_api::RuleFileT>& rule_files,
    const Signal_Behavior& signals, Cell_Definitions& definitions,
    const std::function<void(const std::filesystem::path&)>& before_read);

}
