#ifndef PHYSICELL_CELL_CONFIG_H
#define PHYSICELL_CELL_CONFIG_H

#include "simulation/cell/model/cell_definitions.h"

namespace physicell_api {
struct IntracellularChemistryT;
struct MetabolismT;
struct ModelT;
struct CellTraitsT;
struct ProteinSynthesisT;
}

namespace PhysiCell {

void configure_cell_definitions(const physicell_api::ModelT& root, BioFVM::Microenvironment& microenvironment,
                                Cell_Definitions& definitions);

void configure_cycle_and_death(Cell_Definition& cell, Cell_Definition* parent,
                               const physicell_api::CellTraitsT& phenotype, const Cell_Definitions& definitions);
void configure_volume_mechanics_motility(Cell_Definition& cell, const physicell_api::CellTraitsT& phenotype,
                                         BioFVM::Microenvironment& field, const Cell_Definitions& definitions);
void configure_secretion_and_interactions(Cell_Definition& cell, const physicell_api::CellTraitsT& phenotype,
                                          BioFVM::Microenvironment& field, const Cell_Definitions& definitions);
void configure_cell_biology(Cell_Definition&, const physicell_api::CellTraitsT&, const BioFVM::Microenvironment&);
void configure_intracellular_chemistry(Cell_Definition& cell, const physicell_api::IntracellularChemistryT* node);
void configure_protein_synthesis(Cell_Definition& cell, const physicell_api::ProteinSynthesisT* node);
void configure_metabolism(Cell_Definition& cell, const physicell_api::MetabolismT* metabolism, const BioFVM::Microenvironment& field);

} // namespace PhysiCell

#endif
