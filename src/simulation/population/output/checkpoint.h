#pragma once

#include "simulation/population.h"

namespace PhysiCell::checkpoint
{
class Archive;
}

namespace BioFVM
{
void checkpoint_resident_cells(gpu_resident_cells&, PhysiCell::checkpoint::Archive&);
}
