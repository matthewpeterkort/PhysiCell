#pragma once

#include "simulation/population_setup.h"
#include "simulation/population.h"

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Cell_Definitions;
struct PhysiCell_Settings;

BioFVM::metabolic_program pack_metabolism(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                         const PhysiCell_Settings& settings);
}
