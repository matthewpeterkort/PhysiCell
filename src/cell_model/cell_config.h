#ifndef PHYSICELL_CELL_CONFIG_H
#define PHYSICELL_CELL_CONFIG_H

#include "cell_definitions.h"

namespace PhysiCell {

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* parent,
                               Config_Node config, const Cell_Definitions& definitions);
void configure_volume_mechanics_motility(Cell_Definition& cell, Config_Node config,
                                         Microenvironment& field, const Cell_Definitions& definitions);
void configure_secretion_and_interactions(Cell_Definition& cell, Config_Node config,
                                          Microenvironment& field, const Cell_Definitions& definitions);

} // namespace PhysiCell

#endif
