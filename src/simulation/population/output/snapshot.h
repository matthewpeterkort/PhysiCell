#pragma once

#include "simulation/population_snapshot.h"

#include <span>

namespace BioFVM
{
struct gpu_resident_cells;
void capture_resident_cells(gpu_resident_cells&, resident_snapshot&, std::size_t buffered_rows);
void read_projected_rows(gpu_resident_cells&, unsigned int offset,
                         std::span<resident_snapshot_row>, std::span<resident_snapshot_volume>);
}
