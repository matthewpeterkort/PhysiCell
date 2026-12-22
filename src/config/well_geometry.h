#pragma once

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
class Config_Node;
void configure_well_geometry(Config_Node geometry, BioFVM::Microenvironment& field, double initial_ml);
}
