#pragma once

namespace BioFVM { class Microenvironment; }
namespace PhysiCell
{
class Config_Node;
void configure_extracellular_chemistry(Config_Node node, BioFVM::Microenvironment& field);
}
