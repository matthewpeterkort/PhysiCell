#pragma once

namespace BioFVM
{
class Microenvironment;
struct metabolic_program;
}

namespace PhysiCell
{
class Cell_Definitions;
struct PhysiCell_Settings;

BioFVM::metabolic_program pack_metabolism(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                         const PhysiCell_Settings& settings);
}
