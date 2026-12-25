#pragma once

#include <string_view>

namespace BioFVM { class Microenvironment; struct Population_Setup; }
namespace PhysiCell
{
class Cell_Definitions;
void pack_intracellular_chemistry(const Cell_Definitions&, const BioFVM::Microenvironment&,
                                  std::string_view time_units, std::string_view space_units, BioFVM::Population_Setup&);
}
