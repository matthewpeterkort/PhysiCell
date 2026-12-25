#pragma once

namespace physicell_api { struct WellGeometryT; }

namespace BioFVM { class Microenvironment; }

namespace PhysiCell
{
void configure_well_geometry(const physicell_api::WellGeometryT* geometry, BioFVM::Microenvironment& field, double initial_ml);
}
