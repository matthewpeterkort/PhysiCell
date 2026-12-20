#pragma once

#include <cstddef>

namespace BioFVM
{
struct Population_Setup;
struct resident_type;
}

namespace PhysiCell
{
class Cell_Definition;
class Signal_Behavior;

void pack_resident_rules(const Signal_Behavior& dictionary, std::size_t type_count,
                         BioFVM::Population_Setup& initial, Cell_Definition& definition,
                         BioFVM::resident_type& type);
} // namespace PhysiCell
