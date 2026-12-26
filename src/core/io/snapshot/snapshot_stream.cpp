#include "simulation/population/output/capture/snapshot.h"
#include "simulation/population/snapshot.h"
#include "snapshot_projection.h"
#include "snapshot.h"
#include "io/snapshot/snapshot_paths.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <future>
#include <vector>

namespace PhysiCell
{
using BioFVM::resident_snapshot_row;
using BioFVM::resident_snapshot_volume;

namespace
{
struct Cell_Batch
{
    std::vector<resident_snapshot_row> rows;
    std::vector<resident_snapshot_volume> volumes;
};
}

// Keep one batch in the writer and one in readback. CUDA stays on the
// simulation thread and the manifest is published after the last write.
void capture_snapshot_cells(BioFVM::gpu_resident_cells& cells, BioFVM::resident_snapshot& snapshot,
                            const std::string& base, std::span<const BioFVM::resident_type> types)
{
    capture_resident_cells(cells, snapshot, buffered_projection_rows, types);
    if (snapshot.projection.streamed_ids.empty())
        return;

    const auto width = snapshot.projection.dense_volume ? Volume_Row{}.size() : Projected_Row{}.size();
    auto file = open_matlab_matrix(snapshot_paths::path(base, snapshot_paths::File::cells), width, snapshot.size(), "cells");
    std::array<Cell_Batch, 2> batches;
    std::future<void> previous;
    std::size_t next = 0;
    for (std::size_t offset = 0; offset < snapshot.size();)
    {
        auto& batch = batches[next++ % batches.size()];
        const auto count = std::min(projection_batch_rows, snapshot.size() - offset);
        batch.rows.resize(count);
        if (snapshot.projection.dense_volume)
            batch.volumes.resize(count);
        read_projected_rows(cells, static_cast<unsigned int>(offset), batch.rows, batch.volumes);
        if (previous.valid())
            previous.get();
        previous = std::async(std::launch::async, [&file, &snapshot, &batch, offset] {
            write_streamed_batch(file, std::span{snapshot.projection.streamed_ids}.subspan(offset, batch.rows.size()),
                                 batch.rows, batch.volumes);
        });
        offset += count;
    }
    if (previous.valid())
        previous.get();
    file.finish();
}
} // namespace PhysiCell
