#pragma once

#include "binary_file.h"
#include "simulation/population/snapshot.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace PhysiCell
{
using Imported_Row = std::array<BioFVM::real, 9>;
Imported_Row imported_row(const BioFVM::resident_snapshot& snapshot, std::size_t slot, int type);

using Volume_Row = std::array<BioFVM::real, 21>;
using Projected_Row = std::array<BioFVM::real, 15>;

inline constexpr auto max_exact_snapshot_id = BioFVM::gpu_cell_id{1} << std::numeric_limits<BioFVM::real>::digits;

inline BioFVM::real snapshot_id_matrix_value(BioFVM::gpu_cell_id id) noexcept
{
    return id <= max_exact_snapshot_id ? static_cast<BioFVM::real>(id) : std::numeric_limits<BioFVM::real>::quiet_NaN();
}

inline double radius_from_volume(double volume)
{
    return std::pow(volume / 4.188790204786391, 1.0 / 3.0);
}

// Small frames can drain in the background. Bound the dense matrix to
// 288 MiB before switching to two 18 MiB buffers for larger captures.
inline constexpr std::size_t buffered_projection_rows = 2'097'152;
inline constexpr std::size_t projection_batch_rows = 131'072;
static_assert(sizeof(BioFVM::resident_snapshot_row) == sizeof(BioFVM::gpu_cell_id) + 14 * sizeof(BioFVM::real));
static_assert(sizeof(BioFVM::resident_snapshot_volume) == 3 * sizeof(BioFVM::real));

void write_streamed_batch(Binary_File& file, std::span<BioFVM::gpu_cell_id> ids,
                          std::span<const BioFVM::resident_snapshot_row> rows,
                          std::span<const BioFVM::resident_snapshot_volume> volumes);
void write_projected_rows(Binary_File& file, std::span<const BioFVM::resident_snapshot_row> rows,
                          std::span<const BioFVM::resident_snapshot_volume> volumes);
} // namespace PhysiCell
