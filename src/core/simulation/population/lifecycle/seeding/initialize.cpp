#include "simulation/population/lifecycle/seeding/initialize.h"
#include "simulation/population/setup_data.h"
#include "simulation/population/storage/profiles/setup.h"
#include "simulation/population/storage/columns.h"
#include "simulation/population/lifecycle/seeding/position.h"
#include "simulation/population/lifecycle/seeding/chemical_seed.h"
#include "simulation/spatial/bin_membership.h"
#include "simulation/population/lifecycle/seeding/plate_seed.h"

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
static KOKKOS_FUNCTION resident_cell_state& seed_resident_row(const resident_view& view, cell_slot slot,
    const resident_seed& seed, gpu_cell_id id, custom_seed source = custom_seed::defaults,
    substrate_seed profiles = substrate_seed::defaults)
{
    auto& cell = view.cells.seed(slot, seed.state, id);
    view.plate.seed(slot, view.environment.types, cell.type);
    view.fiber_turnover.seed(slot, view.environment.types, cell.type, view.plate.attached(slot));
    view.extrusion.seed(slot);
    resident_seed_columns(view, slot, seed, source, profiles);
    return cell;
}

static void resident_load_cells(std::size_t work_items, resident_view view, const resident_seed* input,
    cell_slot offset, cell_slot count, gpu_motion_grid mechanics_grid, bool reindex,
    custom_seed source, substrate_seed profiles, const resident_type_index* imports = nullptr)
{
    Kokkos::parallel_for("resident_load_cells", RowRange(ExecutionSpace{}, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto row = static_cast<cell_slot>(flat);
        if (row >= count)
            return;
        const auto slot = offset + row;
        const auto& seed = input[imports ? imports[row] : row];
        auto& cell = seed_resident_row(view, slot, seed, slot, source, profiles);
        if (imports)
        {
            cell.outside = view.kinematics.location(slot).diffusion_voxel < 0;
            cell.active = !cell.outside;
            cell.movable &= !cell.outside;
        }
        if (!imports) view.kinematics.orient(slot, seed.kinematics.orientation);
        if (reindex)
        {
            auto& location = view.kinematics.location(slot);
            location.mechanics_voxel = motion_voxel(mechanics_grid, location.position);
        }
        view.footprints.place(slot, cell, view.plate, view.environment, view.kinematics.frame(), view.kinematics.location(slot).position);
    });
}

static void resident_generate_cells(const ExecutionSpace& space, std::size_t work_items, cell_slot first,
                                    resident_view view, gpu_motion_step grids, const resident_seed* seeds,
                                    cell_slot per_type)
{
    Kokkos::parallel_for("resident_generate_cells", RowRange(space, 0, work_items), KOKKOS_LAMBDA(std::size_t flat) {
        const auto slot = first * resident_block + static_cast<cell_slot>(flat);
        if (slot >= view.runtime.control->count)
            return;
        const auto type = static_cast<unsigned int>(slot / per_type);
        auto& cell = seed_resident_row(view, slot, seeds[type], slot);
        auto& location = view.kinematics.location(slot);
        const auto& bounds = grids.diffusion_grid;
        location = generated_location(bounds, view.environment.well, view.kinematics.frame(), view.runtime.seed, slot);
        view.footprints.place(slot, cell, view.plate, view.environment, view.kinematics.frame(), view.kinematics.location(slot).position);
        view.kinematics.generate(slot, view.runtime.seed, slot, is_planar(bounds.dimension));
        resident_rebin(view, location, cell, grids);

        view.spatial.generate(slot, location.mechanics_voxel, view.runtime.distributed);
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
                cell.phase = view.cycle.types[cell.type].live_phase + entry.index;
                cell.elapsed = 0;
                view.volume.scale_targets(slot, entry.value);
                chemistry.seed(slot, cell.type, cell.phase, cell.volume.total_volume, view.runtime.seed, cell.id, view.volume(slot).nuclear);
            }
            plate_seed measured;
            for (auto j = i; j < end; ++j)
            {
                const auto& value = values[j];
                if (value.quantity == measured_quantity::secretion)
                    view.secretion.set_secretion(slot, value.index, value.value);
                if (value.quantity == measured_quantity::elapsed) cell.elapsed = value.value;
                measured.assign(value);
            }
            view.plate.measure(slot, measured.gap, measured.attached);
            view.fiber_turnover.measure(slot, view.environment.types, cell.type, view.plate.attached(slot));
            view.footprints.measure(slot, cell, view.plate, view.environment, view.kinematics.frame(),
                                    view.kinematics.location(slot).position, measured.area, measured.traction);
            if (!chemistry.profiles())
                return;
            auto seed = chemical_seed::borrow(chemistry.persistent, slot, cell.type,
                view.intracellular.seed_amounts(slot));
            for (auto j = i; j < end; ++j)
                seed.assign(values[j]);
            seed.finish(cell.phase);
            chemistry.reset_checkpoint(slot, cell.type, cell.phase, cell.volume.total_volume, view.volume(slot).nuclear);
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
    const auto profile_source = p.view.substrates.initialize(initial.substrate_indices, count, upload_bytes);
    const auto source = p.view.custom_data.initialize(initial.custom_values, count, upload_bytes);
    if (!initial.imports.empty())
    {
        device_buffer<resident_seed> seeds;
        const auto* templates = seeds.upload(seeds_by_type);
        if (initial.imports.size() != count)
            throw std::invalid_argument("Initial cell type count differs from the location count");
        p.view.kinematics.import(initial.imports.orientations, count, upload_bytes);
        device_buffer<resident_type_index> staging;
        staging.reserve(static_cast<std::size_t>(std::min<cell_slot>(count, resident_transfer_rows)));
        for (cell_slot offset = 0; offset < count; )
        {
            const auto rows = std::min<cell_slot>(resident_transfer_rows, count - offset);
            staging.upload(std::span{initial.imports.types}.subspan(offset, rows));
            resident_load_cells(static_cast<std::size_t>(resident_blocks(rows)) * resident_block, p.view, templates, offset, rows,
                p.execution.motion.mechanics_grid, p.spatial.implicit_mechanics_bins, source, profile_source, staging.data());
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
                p.execution.motion.mechanics_grid, p.spatial.implicit_mechanics_bins, source, profile_source);
            offset += rows;
        }
    }
    apply_measurements(p.view, 0, initial.measurements);
    // Seed kernels clear each rate row. Overlay imported rates once, in slot order.
    p.view.rule_state.overlay(initial.initial_rates, count, upload_bytes);
}

void generate_population(gpu_resident_cells& p, cell_slot count, cell_slot per_type,
                                std::span<const resident_seed> seeds_by_type)
{
    device_buffer<resident_seed> seeds;
    const auto* templates = seeds.upload(seeds_by_type);
    p.execution.field.devices.dispatch(resident_blocks(count),
                             [&](const ExecutionSpace& space, auto first, auto blocks)
                             {
                                 resident_generate_cells(space, static_cast<std::size_t>(blocks) * resident_block,
                                                         first, p.view, p.execution.motion, templates, per_type);
                             });
    if (p.view.spatial.members)
    {
        resident_order_initial_bins(static_cast<std::size_t>(resident_blocks(p.spatial.mechanics_voxels)) * resident_block,
            p.spatial.mechanics_voxels, p.spatial.heads.data(), p.spatial.tails.data(), p.spatial.members.data());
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
        seed.volume.resize(seed.state.volume, inserted.total_volume);
        auto& cell = seed_resident_row(view, slot, seed, first_id + row);
        auto& location = view.kinematics.location(slot);
        location = inserted_location(inserted.position);
        view.footprints.place(slot, cell, view.plate, view.environment, view.kinematics.frame(), view.kinematics.location(slot).position);
        resident_rebin(view, location, cell, grids);
        view.kinematics.generate(slot, view.runtime.seed, cell.id, is_planar(grids.diffusion_grid.dimension));
    });
}

static void link_insertions(resident_view view, cell_slot first, cell_slot end)
{
    Kokkos::parallel_for("link_insertions", RowRange(ExecutionSpace{}, 0, 1), KOKKOS_LAMBDA(std::size_t) {
        for (auto slot = first; slot < end; ++slot)
            view.spatial.append_to_bin(slot, view.kinematics.location(slot).mechanics_voxel);
    });
}

std::uint64_t insert_resident_cells(gpu_resident_cells& p, std::span<const scheduled_cell> batch,
                                    std::span<const initial_measurement> measurements)
{
    if (batch.empty())
        return gpu_no_cell;
    if (!p.cycle.insertion_seeds.data())
        throw std::logic_error("Scheduled cell templates are missing");
    const auto started = std::chrono::steady_clock::now();
    auto next = p.execution.control.read();
    if (next.position_error || next.exhausted)
        throw std::runtime_error("Invalid resident state before scheduled insertion");
    const auto first = next.count;
    const auto first_id = next.next_id;
    if (batch.size() > p.view.runtime.capacity || !next.reserve_daughters(p.view.runtime.capacity, static_cast<cell_slot>(batch.size())))
        throw std::runtime_error("Scheduled cell batch exceeds available slots or stable IDs");
    if (p.execution.columns.paged())
        p.execution.columns.resize(next.count, p.history.rows());
    device_buffer<scheduled_cell> staging;
    staging.reserve(std::min<std::size_t>(batch.size(), resident_transfer_rows));
    for (std::size_t offset = 0; offset < batch.size();)
    {
        const auto rows = std::min(staging.capacity(), batch.size() - offset);
        staging.upload(batch.subspan(offset, rows));
        p.execution.field.devices.dispatch(device_scope::primary, resident_blocks(rows),
                                 [&](const ExecutionSpace& space, auto, auto blocks)
                                 {
                                     seed_insertions(space, static_cast<std::size_t>(blocks) * resident_block, p.view,
                                                     p.execution.motion, p.cycle.insertion_seeds.data(), staging.data(),
                                                     first + static_cast<cell_slot>(offset), first_id + offset,
                                                     static_cast<cell_slot>(rows));
                                 });
        offset += rows;
    }
    apply_measurements(p.view, first, measurements);
    if (p.view.plate.enabled() && p.execution.field.column.layered() && std::any_of(measurements.begin(), measurements.end(),
        [](const auto& m) { return m.quantity == measured_quantity::plate_gap && m.value > 0; }))
        p.sample_clearance = true;
    if (p.view.spatial.members)
    {
        // Linked mechanics observes stable insertion order inside each voxel.
        link_insertions(p.view, first, next.count);
    }
    p.execution.control.publish(next);
    if (p.execution.refresh_work_rows)
        p.execution.schedule(next.count, p.view.runtime.capacity);
    p.keys.reset();
    p.projection.invalidate();
    if (p.report_phase_times)
        std::clog << "CUDA insertion rows " << batch.size() << " staged_bytes "
                  << staging.capacity() * sizeof(scheduled_cell) << " upload_bytes " << batch.size_bytes()
                  << " seconds " << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << '\n';
    return first_id;
}
} // namespace BioFVM
