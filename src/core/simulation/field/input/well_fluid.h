#pragma once

namespace physicell_api { struct WellFluidT; }

namespace BioFVM { class Microenvironment; }
namespace PhysiCell
{
struct PhysiCell_Settings;

void configure_well_fluid(const physicell_api::WellFluidT* node, BioFVM::Microenvironment& field, const PhysiCell_Settings& settings);
}
