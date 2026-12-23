#pragma once

namespace BioFVM { class Microenvironment; }
namespace PhysiCell
{
class Config_Node;
struct PhysiCell_Settings;

void configure_well_fluid(Config_Node node, BioFVM::Microenvironment& field, const PhysiCell_Settings& settings);
}
