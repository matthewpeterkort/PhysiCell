#pragma once

namespace PhysiCell
{

class Cell_Definitions;
class Config_Node;
class Signal_Behavior;

bool setup_cell_rules(Config_Node rules, const Signal_Behavior& signals, Cell_Definitions& definitions);

}
