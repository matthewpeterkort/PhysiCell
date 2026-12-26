#include "simulation/population/snapshot.h"
#include "simulation/mechanics/contact/forces.h"
#include "simulation/mechanics/voronoi/anchorage.h"
#include "simulation/mechanics/voronoi/basal_fibers.h"
#include "simulation/mechanics/voronoi/balance.h"
#include "simulation/motion_grid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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
        return cells.locations[i].diffusion_voxel >= 0 && (!cells.plate.tracked || cells.plate.rows[i].attached);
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

struct pair_bin_row
{
    unsigned int voxel;
    cell_slot row;
};

struct captured_pair_system
{
    const resident_snapshot& snapshot;
    gpu_motion_grid grid;
    std::span<const resident_type> types;
    std::span<const real> affinities;
    std::vector<resident_pair_cell> cells;
    std::vector<unsigned int> affinity_overrides;
    std::vector<unsigned int> masks, prefixes;
    std::vector<cell_slot> offsets, slots;
    real maximum_extent{};

    captured_pair_system(const resident_snapshot& frame, gpu_motion_grid mechanics,
                         std::span<const resident_type> mechanical_types, std::span<const real> base_affinities)
        : snapshot(frame), grid(mechanics), types(mechanical_types), affinities(base_affinities),
          cells(frame.size()), affinity_overrides(frame.size()),
          masks(static_cast<std::size_t>(voxel_count_for(mechanics) / 32 + 1))
    {
        std::vector<pair_bin_row> rows;
        rows.reserve(frame.size());
        for (std::size_t i = 0; i < frame.size(); ++i)
        {
            const auto& cell = frame.cell(i);
            const auto radius = frame.footprints.tracked ? frame.footprints.rows[i].radius() : cell.radius;
            cells[i] = {radius, cell.type, cell.movable && !cell.outside, types[cell.type].wall};
            affinity_overrides[i] = cell.affinity_profile;
            if (cell.outside) continue;
            const auto& position = frame.locations[i].position;
            const auto voxel = motion_voxel(grid, position);
            if (voxel < 0) continue;
            const auto index = static_cast<unsigned int>(voxel);
            masks[index / 32] |= 1u << (index % 32);
            rows.push_back({index, static_cast<cell_slot>(i)});
        }

        std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.voxel < b.voxel; });
        prefixes.resize(masks.size());
        unsigned int occupied = 0;
        for (std::size_t word = 0; word < masks.size(); ++word)
        {
            prefixes[word] = occupied;
            occupied += occupied_bins::popcount(masks[word]);
        }
        offsets.resize(static_cast<std::size_t>(occupied) + 1);
        slots.reserve(rows.size());
        unsigned int rank = 0;
        unsigned int previous = std::numeric_limits<unsigned int>::max();
        for (const auto& row : rows)
        {
            if (row.voxel != previous)
            {
                offsets[rank++] = static_cast<cell_slot>(slots.size());
                previous = row.voxel;
            }
            slots.push_back(row.row);
        }
        offsets[rank] = static_cast<cell_slot>(slots.size());

        auto view = geometry();
        for (std::size_t i = 0; i < cells.size(); ++i)
        {
            const auto extent = std::max(cells[i].radius, pair_cell_reach(view, static_cast<cell_slot>(i)));
            maximum_extent = std::max(maximum_extent, extent);
        }
    }

    static std::uint64_t voxel_count_for(const gpu_motion_grid& mechanics)
    {
        std::uint64_t count = 1;
        for (const auto extent : mechanics.extent)
        {
            if (!extent || count > std::numeric_limits<std::uint64_t>::max() / extent)
                throw std::invalid_argument("finite_voronoi snapshot has an invalid mechanics grid");
            count *= extent;
        }
        if (count > std::numeric_limits<unsigned int>::max())
            throw std::invalid_argument("finite_voronoi snapshot has an invalid mechanics grid");
        return count;
    }

    pair_geometry<resident_pair_cell> geometry() const
    {
        pair_geometry<resident_pair_cell> view{};
        view.domain = grid;
        view.cells = cells.data();
        view.positions = snapshot.locations.data();
        view.voxel_offsets = offsets.data();
        view.voxel_cells = slots.data();
        view.affinities = affinities.data();
        view.affinity_overrides = affinity_overrides.data();
        view.types = static_cast<unsigned int>(types.size());
        view.maximum_extent = &maximum_extent;
        view.mechanical_types = types.data();
        view.occupied = {masks.data(), prefixes.data()};
        view.rule_rates = snapshot.rule_rates.layout ? snapshot.rule_rates.layout->view() : rule_rate_index{};
        view.rule_values = snapshot.rule_rates.values.data();
        view.rule_width = snapshot.rule_rates.width;
        return view;
    }
};

struct host_rows
{
    std::size_t count;

    template<class Body>
    void reduce(const char*, Body body, double& sum) const
    {
        sum = 0;
        for (std::size_t i = 0; i < count; ++i) body(i, sum);
    }

    template<class Body>
    void each(const char*, Body body) const
    {
        for (std::size_t i = 0; i < count; ++i) body(i);
    }
};
}

void resident_snapshot::measure_sheet(const voronoi::parameters& law, const gpu_motion_grid& grid,
                                      std::span<const resident_type> types, std::span<const real> affinities)
{
    sheet.tracked = law.enabled();
    sheet.basal_fibers = law.basal_fibers.half_area_um2 > 0;
    sheet.anchorage = law.anchorage.half_area_um2 > 0;
    sheet.rows.clear();
    if (!sheet.tracked) return;
    const captured_sheet captured(*this, 2 * law.radius_um);
    sheet.rows.resize(size());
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
            const auto load = footprints.tracked && cell(i).death < 0 ? footprints.rows[i].traction : real(0);
            const auto budget = voronoi::basal_force_budget::recruit(shapes[i], load, law);
            sheet.rows[i] = {shapes[i], voronoi::elastic_force(captured, i, shapes, law),
                             voronoi::edge_propulsion(shapes[i], budget.recruited_pN, law)};
            if (sheet.basal_fibers)
            {
                const auto* direction = cell(i).motility;
                sheet.rows[i].fibers = budget.allocate({direction[0], direction[1]}, law);
            }
            if (sheet.anchorage)
            {
                const auto contact = voronoi::basal_anchorage::measure(captured, i, shapes, law);
                sheet.rows[i].local_area_um2 = contact.mean_area_um2;
                sheet.rows[i].drag_pN_min_per_um = real(law.drag_pN_min_per_um * contact.drag_ratio);
            }
        }

    if (!sheet.basal_fibers) return;
    const captured_pair_system pairs(*this, grid, types, affinities);
    const auto pair_geometry = pairs.geometry();
    std::vector<voronoi::dissipation_row> rows(law.normal_drag_pN_min_per_um > 0 ? size() : 0);
    std::vector<voronoi::dissipative_link> links;
    if (law.normal_drag_pN_min_per_um > 0)
        links.reserve(6 * size());
    const auto link_scale = double(law.normal_drag_pN_min_per_um) / law.drag_pN_min_per_um;
    for (std::size_t i = 0; i < size(); ++i)
    {
        if (!rows.empty()) rows[i].relative_drag = 1;
        if (!captured.included(i) || !cell(i).movable || cell(i).outside) continue;

        gpu_pair_result pair{};
        visit_pairs<false, true, true>(pair_geometry, static_cast<cell_slot>(i), pair, nullptr);
        const auto& observation = sheet.rows[i];
        const voronoi::vector passive{
            observation.elastic_pN.x + law.drag_pN_min_per_um * pair.velocity[0],
            observation.elastic_pN.y + law.drag_pN_min_per_um * pair.velocity[1]};
        const auto active = observation.propulsion_pN + observation.fibers.crawl_pN;
        if (law.normal_drag_pN_min_per_um == 0)
        {
            sheet.rows[i].substrate_reaction_pN = passive;
            continue;
        }

        auto& row = rows[i];
        row.relative_drag = sheet.anchorage ? observation.drag_pN_min_per_um / law.drag_pN_min_per_um : 1;
        row.drive = {(passive.x + active.x) / law.drag_pN_min_per_um,
                     (passive.y + active.y) / law.drag_pN_min_per_um};
        row.begin = links.size();
        voronoi::visit_edges<true>(captured, i, law.radius_um, [&](std::size_t j, const voronoi::edge& face) {
            links.push_back(voronoi::dissipative_link::across(static_cast<cell_slot>(j), face, link_scale));
            return true;
        });
        row.end = links.size();
    }
    if (law.normal_drag_pN_min_per_um == 0) return;

    voronoi::solve_balance(size(), rows.data(), links.data(), host_rows{size()});
    for (std::size_t i = 0; i < size(); ++i)
    {
        if (!captured.included(i) || !cell(i).movable || cell(i).outside) continue;
        const auto& row = rows[i];
        const auto& active = sheet.rows[i].propulsion_pN + sheet.rows[i].fibers.crawl_pN;
        sheet.rows[i].substrate_reaction_pN = {
            real(law.drag_pN_min_per_um * row.relative_drag * row.velocity.x - active.x),
            real(law.drag_pN_min_per_um * row.relative_drag * row.velocity.y - active.y)};
    }
}
} // namespace BioFVM
