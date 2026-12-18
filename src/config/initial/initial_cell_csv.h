#pragma once

#include <string>

#include "config/initial/initial_tissue.h"

namespace PhysiCell
{

class Signal_Behavior;

void load_initial_cells_csv(const std::string& filename, const Signal_Behavior& signals,
                            const Cell_Definitions& definitions, const Initial_Cell_Loader& loader);

}
