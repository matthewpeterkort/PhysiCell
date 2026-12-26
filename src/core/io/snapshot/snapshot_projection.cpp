#include "snapshot_projection.h"

#include <algorithm>

namespace PhysiCell
{
using BioFVM::resident_snapshot_row;
using BioFVM::resident_snapshot_volume;

Imported_Row imported_row(const BioFVM::resident_snapshot& snapshot, std::size_t slot, int type)
{
    using BioFVM::real;
    const auto& position = snapshot.records.locations.at(slot).position;
    const auto* direction = snapshot.orientation(slot);
    return {snapshot_id_matrix_value(snapshot.id(slot)), static_cast<real>(snapshot.records.frame.world(position[0], 0)),
            static_cast<real>(snapshot.records.frame.world(position[1], 1)), static_cast<real>(snapshot.records.frame.world(position[2], 2)),
            static_cast<real>(type), direction[0], direction[1], direction[2], snapshot.cell(slot).volume.radius};
}

void write_streamed_batch(Binary_File& file, std::span<BioFVM::gpu_cell_id> ids,
                          std::span<const resident_snapshot_row> rows, std::span<const resident_snapshot_volume> volumes)
{
    // Contact graphs need the exact slot-to-ID mapping after the batch is reused.
    if (ids.size() != rows.size()) throw std::logic_error("Incomplete streamed ID range");
    std::transform(rows.begin(), rows.end(), ids.begin(), [](const auto& row) { return row.id; });
    write_projected_rows(file, rows, volumes);
}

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

} // namespace PhysiCell
