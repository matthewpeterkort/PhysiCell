#pragma once

namespace physicell_api { struct ModelT; }

namespace BioFVM { class Microenvironment; }

namespace PhysiCell {

class Cell_Definitions;
class Signal_Behavior;

Signal_Behavior configure_cell_model(const physicell_api::ModelT& model, BioFVM::Microenvironment& field,
                                     Cell_Definitions& definitions);

}
