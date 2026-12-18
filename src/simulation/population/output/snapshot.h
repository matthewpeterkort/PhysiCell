#pragma once

#include "simulation/population.h"

namespace BioFVM
{
void capture_resident_cells(gpu_resident_cells&, resident_snapshot&, std::size_t buffered_rows);
void read_projected_rows(gpu_resident_cells&, unsigned int offset,
                         std::span<resident_snapshot_row>, std::span<resident_snapshot_volume>);
}
