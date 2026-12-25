#ifndef PHYSICELL_CELL_CONFIG_H
#define PHYSICELL_CELL_CONFIG_H

#include "simulation/cell/model/cell_definitions.h"
#include "io/input/yaml_config.h"

namespace PhysiCell {

void configure_cell_definitions(Config_Node root, BioFVM::Microenvironment& microenvironment,
                                Cell_Definitions& definitions);

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* parent,
                               Config_Node config, const Cell_Definitions& definitions);
void configure_volume_mechanics_motility(Cell_Definition& cell, Config_Node config,
                                         BioFVM::Microenvironment& field, const Cell_Definitions& definitions);
void configure_secretion_and_interactions(Cell_Definition& cell, Config_Node config,
                                          BioFVM::Microenvironment& field, const Cell_Definitions& definitions);
void configure_cell_biology(Cell_Definition&, Config_Node, const BioFVM::Microenvironment&);
void configure_intracellular_chemistry(Cell_Definition& cell, Config_Node node);
void configure_protein_synthesis(Cell_Definition& cell, Config_Node node);
void configure_metabolism(Cell_Definition& cell, Config_Node metabolism, const BioFVM::Microenvironment& field);

} // namespace PhysiCell

#endif
