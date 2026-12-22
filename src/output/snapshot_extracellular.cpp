#include "snapshot.h"
#include "binary_file.h"

#include <algorithm>
#include <array>

namespace PhysiCell
{
void write_extracellular(const std::string& path, const BioFVM::extracellular_program& program,
                         const BioFVM::extracellular_snapshot& captured, std::size_t voxels, unsigned int layers)
{
    static_assert(sizeof(BioFVM::surface_state) == 2 * sizeof(double));
    const auto plane = voxels / layers;
    const auto sites = program.capacity.size();
    const auto extents = voxels * program.channels.size();
    Binary_File file(path);
    if (!captured.surface.empty() || !captured.extent.empty())
    {
        if (captured.surface.size() != sites || captured.extent.size() != extents)
            throw std::runtime_error("Extracellular snapshot dimensions disagree");
        file.write(std::span(captured.surface));
        file.write(std::span(captured.extent));
    }
    else
    {
        // Imported initial snapshots are prepared before resident allocation.
        std::array<BioFVM::surface_state, 1024> buffer{};
        for (std::size_t offset = 0; offset < sites; offset += buffer.size())
        {
            const auto size = std::min(buffer.size(), sites - offset);
            for (std::size_t i = 0; i < size; ++i) buffer[i] = program.initial(offset + i, plane);
            file.write(std::span<const BioFVM::surface_state>(buffer.data(), size));
        }
        const std::array<double, 2048> zeros{};
        for (std::size_t offset = 0; offset < extents; offset += zeros.size())
            file.write(std::span<const double>(zeros.data(), std::min(zeros.size(), extents - offset)));
    }
    file.finish();
}
}
