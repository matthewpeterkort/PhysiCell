#pragma once

#include "cuda/extensions/glioblastoma/model.h"
#include "yaml_config.h"

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Cell_Definitions;

BioFVM::glioblastoma_model configure_glioblastoma(Config_Node node, const Cell_Definitions& definitions,
                                                const BioFVM::Microenvironment& field);
}
