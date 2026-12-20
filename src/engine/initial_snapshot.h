#pragma once

namespace BioFVM
{
struct Population_Setup;
struct resident_snapshot;
}

namespace PhysiCell
{
void project_initial_snapshot_readouts(BioFVM::resident_snapshot& snapshot, BioFVM::Population_Setup& initial);
BioFVM::resident_snapshot take_imported_initial_snapshot(BioFVM::Population_Setup& initial);
} // namespace PhysiCell
