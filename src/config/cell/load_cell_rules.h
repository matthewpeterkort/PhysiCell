#pragma once

#include <filesystem>
#include <functional>

namespace PhysiCell
{

class Cell_Definitions;
class Config_Node;
class Signal_Behavior;

void setup_cell_rules(
    Config_Node rules, const Signal_Behavior& signals, Cell_Definitions& definitions,
    const std::function<void(const std::filesystem::path&)>& before_read);

}
