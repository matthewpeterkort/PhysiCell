#pragma once

#include "simulation/population/snapshot.h"

#include <span>

namespace BioFVM
{
struct gpu_resident_cells;
void capture_resident_cells(gpu_resident_cells&, resident_snapshot&, std::size_t buffered_rows,
                            std::span<const resident_type> types);
void read_projected_rows(gpu_resident_cells&, unsigned int offset,
                         std::span<resident_snapshot_row>, std::span<resident_snapshot_volume>);
}
