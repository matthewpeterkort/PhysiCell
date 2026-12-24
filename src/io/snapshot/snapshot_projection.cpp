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

// Keep the original host math for radii and surface area. Device pow() can
// differ in the last bit even with exactly the same volume inputs.
void write_projected_rows(Binary_File& file, std::span<const resident_snapshot_row> rows,
                          std::span<const resident_snapshot_volume> volumes)
{
    if (volumes.empty())
    {
        std::vector<Projected_Row> batch(8192);
        for (std::size_t start = 0; start < rows.size();)
        {
            const auto count = std::min(batch.size(), rows.size() - start);
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto& row = rows[start + i];
                auto& output = batch[i];
                output[0] = snapshot_id_matrix_value(row.id);
                std::copy_n(row.position, 3, output.begin() + 1);
                output[4] = static_cast<BioFVM::real>(row.type);
                std::copy_n(row.orientation, 3, output.begin() + 5);
                output[8] = static_cast<BioFVM::real>(row.pressure);
                std::copy_n(row.death_rates, BioFVM::resident_death_models, output.begin() + 9);
                output[9 + BioFVM::resident_death_models] = static_cast<BioFVM::real>(row.radius);
                std::copy_n(row.motility, 3, output.begin() + 10 + BioFVM::resident_death_models);
            }
            file.write(std::span<const Projected_Row>(batch.data(), count));
            start += count;
        }
        return;
    }
    if (volumes.size() != rows.size())
        throw std::logic_error("Incomplete snapshot volume data");
    std::vector<Volume_Row> batch(8192);
    for (std::size_t start = 0; start < rows.size();)
    {
        const auto count = std::min(batch.size(), rows.size() - start);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& row = rows[start + i];
            const auto& v = volumes[start + i];
            auto& output = batch[i];
            output[0] = snapshot_id_matrix_value(row.id);
            output[1] = static_cast<BioFVM::real>(row.position[0]);
            output[2] = static_cast<BioFVM::real>(row.position[1]);
            output[3] = static_cast<BioFVM::real>(row.position[2]);
            output[4] = static_cast<BioFVM::real>(v.total);
            output[5] = static_cast<BioFVM::real>(row.type);
            output[6] = static_cast<BioFVM::real>(v.nuclear);
            output[7] = static_cast<BioFVM::real>(v.total - v.nuclear);
            output[8] = static_cast<BioFVM::real>(v.fluid / (v.total + 1e-16));
            output[9] = static_cast<BioFVM::real>(row.orientation[0]);
            output[10] = static_cast<BioFVM::real>(row.orientation[1]);
            output[11] = static_cast<BioFVM::real>(row.orientation[2]);
            output[12] = static_cast<BioFVM::real>(row.pressure);
            output[13] = static_cast<BioFVM::real>(row.death_rates[0]);
            output[14] = static_cast<BioFVM::real>(row.death_rates[1]);
            output[15] = static_cast<BioFVM::real>(row.radius);
            output[16] = static_cast<BioFVM::real>(radius_from_volume(v.nuclear));
            output[17] = static_cast<BioFVM::real>(v.total / radius_from_volume(v.total) * 3.0);
            output[18] = static_cast<BioFVM::real>(row.motility[0]);
            output[19] = static_cast<BioFVM::real>(row.motility[1]);
            output[20] = static_cast<BioFVM::real>(row.motility[2]);
        }
        file.write(std::span<const Volume_Row>(batch.data(), count));
        start += count;
    }
}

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
    if (snapshot.streamed_ids.empty())
        return;

    const auto width = snapshot.dense_volume ? Volume_Row{}.size() : Projected_Row{}.size();
    auto file = open_matlab_matrix(snapshot_paths::path(base, snapshot_paths::File::cells), width, snapshot.size(), "cells");
    std::array<Cell_Batch, 2> batches;
    std::future<void> previous;
    std::size_t next = 0;
    for (std::size_t offset = 0; offset < snapshot.size();)
    {
        auto& batch = batches[next++ % batches.size()];
        const auto count = std::min(projection_batch_rows, snapshot.size() - offset);
        batch.rows.resize(count);
        if (snapshot.dense_volume)
            batch.volumes.resize(count);
        read_projected_rows(cells, static_cast<unsigned int>(offset), batch.rows, batch.volumes);
        if (previous.valid())
            previous.get();
        previous = std::async(std::launch::async, [&file, &snapshot, &batch, offset] {
            // Contact graphs still need the current slot-to-ID mapping.
            for (std::size_t i = 0; i < batch.rows.size(); ++i)
                snapshot.streamed_ids[offset + i] = batch.rows[i].id;
            write_projected_rows(file, batch.rows, batch.volumes);
        });
        offset += count;
    }
    if (previous.valid())
        previous.get();
    file.finish();
}
} // namespace PhysiCell
