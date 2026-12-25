#pragma once

namespace physicell_api { struct ExtracellularChemistryT; }

namespace BioFVM { class Microenvironment; }
namespace PhysiCell
{
void configure_extracellular_chemistry(const physicell_api::ExtracellularChemistryT* node, BioFVM::Microenvironment& field);
}
