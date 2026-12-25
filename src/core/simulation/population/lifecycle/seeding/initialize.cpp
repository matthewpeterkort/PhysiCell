#include "simulation/population/lifecycle/seeding/initialize.h"
#include "simulation/population/setup_data.h"
#include "simulation/population/storage/profiles/setup.h"
#include "simulation/population/storage/columns.h"
#include "simulation/mechanics/motion/directions.h"
#include "simulation/population/lifecycle/seeding/chemical_seed.h"
#include "simulation/spatial/bin_membership.h"
#include "simulation/mechanics/plate/coating.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace BioFVM
{
static KOKKOS_FUNCTION void seed_footprint(const resident_view& view, cell_slot slot, real measured_area = real(0))
{
    if (!view.footprints)
        return;
    const auto& cell = view.cells[slot];
    view.footprints[slot] = seed_cell_footprint(view.plate_types[cell.type].spreading, cell.total_volume,
        cell.radius, view.plate[slot].attached, measured_area, view.coating, view.frame, view.locations[slot].position);
}

static KOKKOS_FUNCTION resident_cell_state& seed_resident_row(const resident_view& view, cell_slot slot,
    const resident_seed& seed, gpu_cell_id id)
{
    auto& cell = view.cells[slot];
    cell = seed.state;
    cell.id = id;
    view.volumes[slot] = seed.volume;
    view.hypoxia.reset(slot, view.types[cell.type].hypoxia);
    if (view.plate) view.plate[slot] = plate_attachment::seed(view.plate_types[cell.type]);
    if (view.extrusion) view.extrusion[slot] = {};
    view.lineage.seed(slot, id);
    resident_seed_columns(view, slot, seed);
    if (view.attacks)
        view.attacks.seed(slot);
    return cell;
}

static KOKKOS_FUNCTION void seed_default_custom_values(const resident_view& view, cell_slot slot, unsigned int type)
{
    if (!view.custom_width)
        return;
    const auto* defaults = view.custom_defaults + static_cast<std::size_t>(type) * view.custom_width;
    auto* custom = resident_custom(view, slot);
    for (unsigned int i = 0; i < view.custom_width; ++i)
        custom[i] = defaults[i];
}

static void resident_load_cells(std::size_t work_items, resident_view view, const resident_seed* input,
    cell_slot offset, cell_slot count, gpu_motion_grid mechanics_grid, bool reindex,
    const resident_type_index* imports = nullptr)
{
    Kokkos::parallel_for("resident_load_cells", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = static_cast<cell_slot>(flat);
        if (row >= count)
            return;
        const auto slot = offset + row;
        const auto& seed = input[imports ? imports[row] : row];
        auto& cell = seed_resident_row(view, slot, seed, slot);
        if (imports)
        {
            cell.outside = view.locations[slot].diffusion_voxel < 0;
            cell.active = !cell.outside;
            cell.movable &= !cell.outside;
        }
        if (view.orientation && !imports)
            view.orientation[slot] = seed.orientation;
        if (reindex)
        {
            auto& location = view.locations[slot];
            location.mechanics_voxel = motion_voxel(mechanics_grid, location.position);
        }
        seed_footprint(view, slot);
    });
}

static void resident_generate_cells(const ExecutionSpace& space, std::size_t work_items, cell_slot first,
                                    resident_view view, gpu_motion_step grids, const resident_seed* seeds,
                                    cell_slot per_type)
{
    Kokkos::parallel_for("resident_generate_cells", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = first * resident_block + static_cast<cell_slot>(flat);
        if (slot >= view.control->count)
            return;
        const auto type = static_cast<unsigned int>(slot / per_type);
        auto& cell = seed_resident_row(view, slot, seeds[type], slot);
        auto& location = view.locations[slot];
        const auto& bounds = grids.diffusion_grid;
        for (unsigned int axis = 0; axis < 3; ++axis)
        {
            if (is_planar(bounds.dimension) && axis == 2)
            {
                location.position[axis] = coordinate{0.0};
                continue;
            }
#if PHYSICELL_FP32
            const auto draw = cell_random_bits(view.seed, 0, slot, 15, axis) >> 32;
            const std::int64_t first_tick = bounds.first_tick[axis];
            const auto span = static_cast<std::uint64_t>(bounds.last_tick[axis] - first_tick);
            const auto offset = static_cast<std::int64_t>((draw * span + (1ULL << 31)) >> 32);
            location.position[axis] = coordinate::from_ticks(static_cast<std::int32_t>(first_tick + offset));
#else
            location.position[axis] = bounds.minimum[axis] + (bounds.maximum[axis] - bounds.minimum[axis]) *
                cell_random(view.seed, 0, slot, 15, axis);
#endif
        }
        if (view.well.grid)
        {
            const auto& grid = *view.well.grid;
            const auto bin = static_cast<unsigned int>(cell_random_bits(view.seed, 0, slot, 15, 5) >> 32);
            const auto site = view.well.sites[(static_cast<std::uint64_t>(bin) * grid.wet_columns) >> 32];
            const auto x = grid.xmin + (site % grid.nx) * grid.dx;
            const auto y = grid.ymin + (site / grid.nx) * grid.dy;
            location.position[0] = coordinate(x + grid.dx * cell_random(view.seed, 0, slot, 15, 0) - view.frame.origin[0]);
            location.position[1] = coordinate(y + grid.dy * cell_random(view.seed, 0, slot, 15, 1) - view.frame.origin[1]);
            if (view.well.wet_column(view.frame.world(location.position[0], 0), view.frame.world(location.position[1], 1)) < 0)
            {
                location.position[0] = coordinate(x + 0.5 * grid.dx - view.frame.origin[0]);
                location.position[1] = coordinate(y + 0.5 * grid.dy - view.frame.origin[1]);
            }
        }
        seed_footprint(view, slot);
        if (view.orientation)
            random_unit_direction(cell_random(view.seed, 0, slot, 15, 3),
                                  cell_random(view.seed, 0, slot, 15, 4), is_planar(bounds.dimension), view.orientation[slot].axes);
        resident_rebin(view, location, cell, grids);

        if (view.members)
        {
            const auto mechanics = location.mechanics_voxel;
            view.members[slot] = {gpu_no_contact, gpu_no_contact, mechanics};
            if (mechanics >= 0)
                view.members[slot].next = exchange_slot(view.heads + mechanics, slot, view.distributed);
        }

        seed_default_custom_values(view, slot, type);
    });
}

// Merge each voxel's unordered list in place. Row order controls the accumulation
// of forces and secretion, so atomic insertion order cannot leak into the timestep.
static void resident_order_initial_bins(std::size_t work_items, unsigned int voxels, cell_slot* heads,
    cell_slot* tails, mechanics_membership_link* members)
{
    Kokkos::parallel_for("resident_order_initial_bins", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto voxel = static_cast<unsigned int>(static_cast<std::size_t>(flat));
        if (voxel >= voxels || heads[voxel] == gpu_no_contact)
            return;
        auto head = heads[voxel];
        cell_slot tail = gpu_no_contact;
        for (std::size_t width = 1;; width *= 2)
        {
            auto left = head;
            head = gpu_no_contact;
            tail = gpu_no_contact;
            cell_slot merges = 0;
            while (left != gpu_no_contact)
            {
                ++merges;
                auto right = left;
                cell_slot left_count = 0;
                while (left_count < width && right != gpu_no_contact)
                {
                    right = members[right].next;
                    ++left_count;
                }
                auto right_count = static_cast<cell_slot>(width);
                while (left_count || (right_count && right != gpu_no_contact))
                {
                    cell_slot slot;
                    if (left_count && (!right_count || right == gpu_no_contact || left < right))
                    {
                        slot = left;
                        left = members[left].next;
                        --left_count;
                    }
                    else
                    {
                        slot = right;
                        right = members[right].next;
                        --right_count;
                    }
                    if (tail == gpu_no_contact)
                        head = slot;
                    else
                        members[tail].next = slot;
                    members[slot].previous = tail;
                    tail = slot;
                }
                left = right;
            }
            members[tail].next = gpu_no_contact;
            if (merges == 1)
                break;
        }
        heads[voxel] = head;
        if (tails)
            tails[voxel] = tail;
    });
}

static void apply_measurements(resident_view view, cell_slot first, std::span<const initial_measurement> input)
{
    if (input.empty())
        return;
    device_buffer<initial_measurement> staging;
    staging.reserve(std::min<std::size_t>(input.size(), resident_transfer_rows));
    while (!input.empty())
    {
        auto count = std::min(input.size(), staging.capacity());
        while (count < input.size() && count && input[count].row == input[count - 1].row)
            --count;
        if (!count)
            throw std::length_error("One measurement row exceeds the staging buffer");
        const auto* values = staging.upload(input.first(count));
        Kokkos::parallel_for("seed_measurements", RowRange(ExecutionSpace{}, 0, count), KOKKOS_LAMBDA(std::size_t i) {
            const auto row = values[i].row;
            if (i && values[i - 1].row == row)
                return;
            auto end = i + 1;
            while (end < count && values[end].row == row)
                ++end;
            const auto slot = first + row;
            auto& cell = view.cells[slot];
            const auto& chemistry = view.chemistry;
            // Establish phase first even when its CSV column comes last.
            for (auto j = i; j < end; ++j)
            {
                const auto& entry = values[j];
                if (entry.quantity != measured_quantity::phase)
                    continue;
                cell.phase = view.types[cell.type].live_phase + entry.index;
                cell.elapsed = 0;
                if (view.nuclear_target)
                    view.nuclear_target[slot] *= entry.value;
                if (view.cytoplasmic_target)
                    view.cytoplasmic_target[slot] *= entry.value;
                chemistry.seed(slot, cell.type, cell.phase, cell.total_volume, view.seed, cell.id, view.volumes[slot].nuclear);
            }
            real area = 0;
            real traction = -1;
            for (auto j = i; j < end; ++j)
            {
                const auto& value = values[j];
                if (value.quantity == measured_quantity::secretion)
                    view.rates.set_secretion(slot, value.index, value.value);
                if (value.quantity == measured_quantity::plate_area) area = value.value;
                if (value.quantity == measured_quantity::plate_traction) traction = value.value;
                if (value.quantity == measured_quantity::elapsed) cell.elapsed = value.value;
                if (value.quantity == measured_quantity::plate_gap) view.plate[slot].gap_um = value.value;
                if (value.quantity == measured_quantity::plate_attached) view.plate[slot].attached = value.value != 0;
            }
            if (view.footprints)
            {
                seed_footprint(view, slot, area);
                if (traction >= 0) view.footprints[slot].traction = traction;
            }
            if (!chemistry.profiles)
                return;
            chemical_seed seed{chemistry.profiles[cell.type], chemistry.species,
                chemistry.width ? &chemistry.internal(slot, 0) : nullptr,
                view.intracellular.width ? view.intracellular.row(slot).data() : nullptr,
                chemistry.replication ? chemistry.replication + slot : nullptr,
                chemistry.damage ? chemistry.damage + slot : nullptr,
                chemistry.classes, chemistry.lesions ? chemistry.counts(slot) : nullptr,
                chemistry.mitosis ? chemistry.mitosis + slot : nullptr};
            for (auto j = i; j < end; ++j)
                seed.assign(values[j]);
            seed.finish(cell.phase);
            chemistry.reset_checkpoint(slot, cell.type, cell.phase, cell.total_volume, view.volumes[slot].nuclear);
        });
        input = input.subspan(count);
    }
}

void load_imports(gpu_resident_cells& p, const Population_Setup& initial,
                         std::span<const resident_seed> seeds_by_type, resident_profile_tables& profiles)
{
    if constexpr (sizeof(cell_slot) < sizeof(std::size_t))
        if (initial.locations.size() > std::numeric_limits<cell_slot>::max())
            throw std::length_error("Initial cell count exceeds the configured slot range");
    const auto count = static_cast<cell_slot>(initial.locations.size());
    if (!initial.imports.empty())
    {
        device_buffer<resident_seed> seeds;
        const auto* templates = seeds.upload(seeds_by_type);
        if (initial.imports.size() != count)
            throw std::invalid_argument("Initial cell type count differs from the location count");
        if (p.view.orientation)
        {
            const auto& directions = initial.imports.orientations;
            if (directions.size() != count)
                throw std::invalid_argument("Initial cell orientation count differs from the location count");
            upload_bytes(p.view.orientation, directions.data(),
                                  directions.size() * sizeof(resident_direction));
        }
        device_buffer<resident_type_index> staging;
        staging.reserve(static_cast<std::size_t>(std::min<cell_slot>(count, resident_transfer_rows)));
        for (cell_slot offset = 0; offset < count; )
        {
            const auto rows = std::min<cell_slot>(resident_transfer_rows, count - offset);
            staging.upload(std::span{initial.imports.types}.subspan(offset, rows));
            resident_load_cells(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, templates, offset, rows,
                p.motion.mechanics_grid, p.implicit_mechanics_bins, staging.data());
            offset += rows;
        }
    }
    else if (count)
    {
        std::vector<resident_seed> packed(static_cast<std::size_t>(std::min<cell_slot>(count, resident_transfer_rows)));
        device_buffer<resident_seed> staging;
        staging.reserve(packed.size());
        for (cell_slot offset = 0; offset < count; )
        {
            const auto rows = std::min<cell_slot>(resident_transfer_rows, count - offset);
            for (cell_slot row = 0; row < rows; ++row)
                packed[row] = profiles.pack(initial.cells[offset + row]);
            staging.upload(std::span{packed}.first(rows));
            resident_load_cells(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, staging.data(), offset, rows,
                p.motion.mechanics_grid, p.implicit_mechanics_bins);
            offset += rows;
        }
    }
    apply_measurements(p.view, 0, initial.measurements);
    // Seed kernels clear each rate row. Overlay imported rates once, in slot order.
    if (!initial.initial_rates.empty())
        upload_bytes(p.view.rule_state.rates, initial.initial_rates.data(), initial.initial_rates.size() * sizeof(real));
}

void generate_population(gpu_resident_cells& p, cell_slot count, cell_slot per_type,
                                std::span<const resident_seed> seeds_by_type)
{
    device_buffer<resident_seed> seeds;
    const auto* templates = seeds.upload(seeds_by_type);
    p.field.devices.dispatch(resident_blocks(count),
                             [&](const ExecutionSpace& space, auto first, auto blocks)
                             {
                                 resident_generate_cells(space, static_cast<std::size_t>(blocks) * resident_block,
                                                         first, p.view, p.motion, templates, per_type);
                             });
    if (p.view.members)
    {
        resident_order_initial_bins(static_cast<std::size_t>(resident_blocks(p.mechanics_voxels)) * resident_block,
            p.mechanics_voxels, p.heads.data(), p.tails.data(), p.members.data());
    }
}

static void seed_insertions(const ExecutionSpace& space, std::size_t work_items, resident_view view,
                            gpu_motion_step grids, const resident_seed* templates, const scheduled_cell* input,
                            cell_slot first, gpu_cell_id first_id, cell_slot count)
{
    Kokkos::parallel_for("seed_insertions", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = static_cast<cell_slot>(flat);
        if (row >= count)
            return;
        const auto slot = first + row;
        const auto& inserted = input[row];
        auto seed = templates[inserted.type];
        if (inserted.total_volume > 0)
        {
            const auto ratio = inserted.total_volume / seed.state.total_volume;
            seed.volume.nuclear *= ratio;
            seed.volume.fluid *= ratio;
            seed.volume.nuclear_solid *= ratio;
            seed.volume.cytoplasmic_solid *= ratio;
            seed.state.total_volume = inserted.total_volume;
            seed.state.radius = pow(inserted.total_volume / real(4.188790204786391), real(1) / real(3));
            seed.nuclear_target *= ratio;
            seed.cytoplasmic_target *= ratio;
            seed.rupture_volume *= ratio;
        }
        auto& cell = seed_resident_row(view, slot, seed, first_id + row);
        auto& location = view.locations[slot];
        for (int axis = 0; axis < 3; ++axis)
            location.position[axis] = inserted.position[axis];
        seed_footprint(view, slot);
        resident_rebin(view, location, cell, grids);
        if (view.orientation)
            random_unit_direction(cell_random(view.seed, 0, cell.id, 15, 3),
                                  cell_random(view.seed, 0, cell.id, 15, 4), is_planar(grids.diffusion_grid.dimension),
                                  view.orientation[slot].axes);
        if (view.spring_counts)
            view.spring_counts[slot] = 0;
        seed_default_custom_values(view, slot, inserted.type);
    });
}

static void link_insertions(resident_view view, cell_slot first, cell_slot end)
{
    Kokkos::parallel_for("link_insertions", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (auto slot = first; slot < end; ++slot)
            resident_append_to_bin(view, slot, view.locations[slot].mechanics_voxel);
    });
}

std::uint64_t insert_resident_cells(gpu_resident_cells& p, std::span<const scheduled_cell> batch,
                                    std::span<const initial_measurement> measurements)
{
    if (batch.empty())
        return gpu_no_cell;
    if (!p.insertion_seeds.data())
        throw std::logic_error("Scheduled cell templates are missing");
    const auto started = std::chrono::steady_clock::now();
    resident_control next{};
    download_bytes(&next, p.control.data(), sizeof(next));
    if (next.position_error || next.exhausted)
        throw std::runtime_error("Invalid resident state before scheduled insertion");
    const auto first = next.count;
    const auto first_id = next.next_id;
    if (batch.size() > p.view.capacity || !next.reserve_daughters(p.view.capacity, static_cast<cell_slot>(batch.size())))
        throw std::runtime_error("Scheduled cell batch exceeds available slots or stable IDs");
    if (p.columns.paged())
        p.columns.resize(next.count, p.contact_rows);
    device_buffer<scheduled_cell> staging;
    staging.reserve(std::min<std::size_t>(batch.size(), resident_transfer_rows));
    for (std::size_t offset = 0; offset < batch.size();)
    {
        const auto rows = std::min(staging.capacity(), batch.size() - offset);
        staging.upload(batch.subspan(offset, rows));
        p.field.devices.dispatch(device_scope::primary, resident_blocks(rows),
                                 [&](const ExecutionSpace& space, auto, auto blocks)
                                 {
                                     seed_insertions(space, static_cast<std::size_t>(blocks) * resident_block, p.view,
                                                     p.motion, p.insertion_seeds.data(), staging.data(),
                                                     first + static_cast<cell_slot>(offset), first_id + offset,
                                                     static_cast<cell_slot>(rows));
                                 });
        offset += rows;
    }
    apply_measurements(p.view, first, measurements);
    if (p.view.plate && p.field.column.layered() && std::any_of(measurements.begin(), measurements.end(),
        [](const auto& m) { return m.quantity == measured_quantity::plate_gap && m.value > 0; }))
        p.sample_clearance = true;
    if (p.view.members)
    {
        // Linked mechanics observes stable insertion order inside each voxel.
        link_insertions(p.view, first, next.count);
    }
    upload_bytes(p.control.data(), &next, sizeof(next));
    if (p.refresh_work_rows)
        schedule_population(p, next.count, p.view.capacity);
    p.diffusion_index_dirty = true;
    p.projected_count = 0;
    if (p.report_phase_times)
        std::clog << "CUDA insertion rows " << batch.size() << " staged_bytes "
                  << staging.capacity() * sizeof(scheduled_cell) << " upload_bytes " << batch.size_bytes()
                  << " seconds " << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << '\n';
    return first_id;
}
} // namespace BioFVM
