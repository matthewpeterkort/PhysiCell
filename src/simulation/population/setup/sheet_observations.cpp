#include "simulation/population/snapshot.h"
#include "simulation/mechanics/voronoi/basal_fibers.h"

#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace BioFVM
{
namespace
{
// Reconstruct at the actual save time. Mechanics scratch describes the
// preceding step and can refer to slots that no longer exist after division.
struct captured_sheet
{
    const resident_snapshot& cells;
    struct neighbor
    {
        std::size_t row;
        voronoi::vector offset;
    };
    std::vector<std::vector<neighbor>> adjacent;

    bool included(std::size_t i) const
    {
        return cells.locations[i].diffusion_voxel >= 0 && (!cells.tracks_plate || cells.plate[i].attached);
    }

    captured_sheet(const resident_snapshot& snapshot, real reach) : cells(snapshot), adjacent(snapshot.size())
    {
        std::map<std::pair<double, double>, std::vector<std::size_t>> bins;
        for (std::size_t i = 0; i < cells.size(); ++i)
        {
            if (!included(i)) continue;
            const auto& a = cells.locations[i].position;
            const auto x = std::floor(double(local_real(a[0])) / reach);
            const auto y = std::floor(double(local_real(a[1])) / reach);
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const auto found = bins.find({x + dx, y + dy});
                    if (found == bins.end()) continue;
                    for (auto j : found->second)
                    {
                        const auto& b = cells.locations[j].position;
                        const voronoi::vector delta{coordinate_delta(b[0], a[0]), coordinate_delta(b[1], a[1])};
                        if (dot(delta, delta) >= reach * reach) continue;
                        adjacent[i].push_back({j, delta});
                        adjacent[j].push_back({i, {-delta.x, -delta.y}});
                    }
                }
            bins[{x, y}].push_back(i);
        }
    }

    real volume(std::size_t i) const { return cells.cell(i).phenotype.total; }

    template<class Visit>
    bool each(std::size_t i, Visit visit) const
    {
        for (const auto& entry : adjacent[i])
            if (!visit(entry.row, entry.offset)) return false;
        return true;
    }
};
}

void resident_snapshot::measure_sheet(const voronoi::parameters& law)
{
    tracks_sheet = law.enabled();
    tracks_basal_fibers = law.basal_fibers.half_area_um2 > 0;
    tracks_anchorage = law.anchorage.half_area_um2 > 0;
    sheet.clear();
    if (!tracks_sheet) return;
    const captured_sheet captured(*this, 2 * law.radius_um);
    sheet.resize(size());
    std::vector<voronoi::shape> shapes(size());
    for (std::size_t i = 0; i < size(); ++i)
    {
        if (!captured.included(i)) continue;
        shapes[i] = voronoi::measure(captured, i, law.radius_um);
        if (!(shapes[i].area > 0 && std::isfinite(shapes[i].area)))
            throw std::invalid_argument("finite_voronoi needs distinct centers and finite cell areas");
    }
    for (std::size_t i = 0; i < size(); ++i)
        if (captured.included(i))
        {
            const auto load = tracks_spreading && cell(i).death < 0 ? footprints[i].traction : real(0);
            const auto budget = voronoi::basal_force_budget::recruit(shapes[i], load, law);
            sheet[i] = {shapes[i], voronoi::elastic_force(captured, i, shapes, law),
                        voronoi::edge_propulsion(shapes[i], budget.recruited_pN, law)};
            if (tracks_basal_fibers)
            {
                const auto* direction = cell(i).motility;
                sheet[i].fibers = budget.allocate({direction[0], direction[1]}, law);
            }
            if (tracks_anchorage)
            {
                const auto contact = voronoi::basal_anchorage::measure(captured, i, shapes, law);
                sheet[i].local_area_um2 = contact.mean_area_um2;
                sheet[i].drag_pN_min_per_um = real(law.drag_pN_min_per_um * contact.drag_ratio);
            }
        }
}
} // namespace BioFVM
