#include "snapshot.h"
#include "binary_file.h"

#include <algorithm>
#include <stdexcept>

namespace PhysiCell
{
using BioFVM::real;

namespace
{
// Both legacy matrices start with voxel centers and volume. Only the
// concentration matrix has additional substrate rows.
void write_grid(const std::string& path, std::string_view name, const BioFVM::Cartesian_Mesh& mesh,
                std::size_t substrates, std::span<const real> values, std::span<const double> columns)
{
    const std::size_t voxels = mesh.voxel_count();
    const bool uniform = values.size() == substrates;
    const auto width = 4 + substrates;
    const auto wet = std::count_if(columns.begin(), columns.end(), [](double v) { return v > 0; });
    auto file = open_matlab_matrix(path, width, voxels, name);
    constexpr std::size_t batch = 16384;
    std::vector<real> rows(std::min(voxels, batch) * width);
    for (std::size_t start = 0; start < voxels; start += batch)
    {
        const auto count = std::min(batch, voxels - start);
        for (std::size_t i = 0; i < count; ++i)
        {
            auto* row = rows.data() + i * width;
            const auto center = mesh.voxel_center(start + i);
            std::transform(center.begin(), center.end(), row, [](double value) { return static_cast<real>(value); });
            row[3] = static_cast<real>(mesh.dV);
            if (!columns.empty())
            {
                const double share = columns[(start + i) % columns.size()];
                row[3] = real(mesh.dV * columns.size() * share);
                row[2] = real(center[2] * wet * share);
            }
            for (std::size_t s = 0; s < substrates; ++s)
                row[4 + s] = values[uniform ? s : s * voxels + start + i];
        }
        file.write(std::span<const real>(rows.data(), count * width));
    }
    file.finish();
}
} // namespace

// A recorded world coordinate can round across a wall. Preserve the actual
// lateral address independently of the scalar format and of cell profiles.
void write_wet_columns(const std::string& path, const BioFVM::resident_snapshot& snapshot,
                       std::span<const double> weights)
{
    if (snapshot.records.locations.size() != snapshot.size() || weights.empty())
        throw std::logic_error("Missing captured wet column addresses");
    Binary_File file(path);
    constexpr std::size_t batch = 16384;
    std::vector<std::uint32_t> columns(std::min(batch, snapshot.size()));
    for (std::size_t first = 0; first < snapshot.size(); first += batch)
    {
        const auto count = std::min(batch, snapshot.size() - first);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto voxel = snapshot.records.locations[first + i].diffusion_voxel;
            if (voxel < 0 || !(weights[voxel % weights.size()] > 0))
                throw std::logic_error("Captured cell outside wet well geometry");
            columns[i] = static_cast<std::uint32_t>(voxel % weights.size());
        }
        file.write(std::span<const std::uint32_t>(columns.data(), count));
    }
    file.finish();
}

void write_snapshot_mesh(const std::string& path, const BioFVM::Cartesian_Mesh& mesh, std::span<const double> columns)
{
    write_grid(path, "mesh", mesh, 0, {}, columns);
}

std::string_view write_snapshot_field(const std::string& path, const BioFVM::Cartesian_Mesh& mesh, std::size_t substrates,
                                      std::span<const real> values, Snapshot_Format format, std::span<const double> columns)
{
    const std::size_t voxels = mesh.voxel_count();
    const bool uniform = values.size() == substrates;
    if (!uniform && values.size() != voxels * substrates)
        throw std::invalid_argument("Captured field size does not match the mesh");

    if (format == Snapshot_Format::compact)
    {
        Binary_File file(path);
        file.write(values);
        file.finish();
        return uniform ? (sizeof(real) == 4 ? "uniform-f32-le" : "uniform-f64-le")
                       : (sizeof(real) == 4 ? "substrate-major-f32-le" : "substrate-major-f64-le");
    }

    write_grid(path, "multiscale_microenvironment", mesh, substrates, values, columns);
    return {};
}

} // namespace PhysiCell
