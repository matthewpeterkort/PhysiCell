#pragma once

namespace BioFVM { class Microenvironment; }

namespace PhysiCell {

class Config_Node;
class Cell_Definitions;
class Signal_Behavior;

Signal_Behavior configure_cell_model(Config_Node model, BioFVM::Microenvironment& field,
                                     Cell_Definitions& definitions);

}
