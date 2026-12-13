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
                std::size_t substrates, std::span<const double> values)
{
    const std::size_t voxels = mesh.voxel_count();
    const bool uniform = values.size() == substrates;
    const auto width = 4 + substrates;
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
            for (std::size_t s = 0; s < substrates; ++s)
                row[4 + s] = static_cast<real>(values[uniform ? s : s * voxels + start + i]);
        }
        file.write(std::span<const real>(rows.data(), count * width));
    }
    file.finish();
}
} // namespace

void write_snapshot_mesh(const std::string& path, const BioFVM::Cartesian_Mesh& mesh)
{
    write_grid(path, "mesh", mesh, 0, {});
}

std::string_view write_snapshot_field(const std::string& path, const BioFVM::Microenvironment& field,
                                      std::span<const double> values, Snapshot_Format format)
{
    const std::size_t voxels = field.number_of_voxels();
    const std::size_t substrates = field.number_of_densities();
    const bool uniform = values.size() == substrates;
    if (!uniform && values.size() != voxels * substrates)
        throw std::invalid_argument("Captured field size does not match the mesh");

    if (format == Snapshot_Format::compact)
    {
        Binary_File file(path);
        constexpr std::size_t batch_size = 16'384;
        std::vector<real> batch(std::min(values.size(), batch_size));
        for (std::size_t first = 0; first < values.size(); first += batch_size)
        {
            const auto count = std::min(batch_size, values.size() - first);
            std::transform(values.begin() + first, values.begin() + first + count, batch.begin(),
                           [](double value) { return static_cast<real>(value); });
            file.write(std::span<const real>(batch.data(), count));
        }
        file.finish();
        return uniform ? (sizeof(real) == 4 ? "uniform-f32-le" : "uniform-f64-le")
                       : (sizeof(real) == 4 ? "substrate-major-f32-le" : "substrate-major-f64-le");
    }

    write_grid(path, "multiscale_microenvironment", field.mesh, substrates, values);
    return {};
}

} // namespace PhysiCell
