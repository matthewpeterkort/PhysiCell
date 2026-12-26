#include "simulation/population/lifecycle/removal/wash.h"
#include "simulation/mechanics/plate/coating.h"
#include "simulation/population/phases.h"
#include "simulation/population/lifecycle/commit.h"
#include "simulation/population/output/transfer.h"
#include "gpu/algorithms.h"

#include <algorithm>
#include <stdexcept>

namespace BioFVM
{
void advance_plate(gpu_resident_cells& p, real dt, double time)
{
    const auto epoch = p.diffusion_epoch;
    const auto fill = p.field.liquid.capture();
    const auto depth = fill.volume_ml ? real(fill.depth_um()) :
        p.contact_axial ? real(p.motion.diffusion_grid.spacing[2]) : real(0);
    if (p.contact_axial) p.view.axial_depth = depth;
    const auto view = p.view;
    const auto coating = p.coating;
    const auto layers = p.sample_clearance ? p.field.p.nz : 0;
    const auto plane = p.field.p.nx * p.field.p.ny;
    if (layers) p.diffusion_index_dirty = true;
    const auto settle = KOKKOS_LAMBDA(std::size_t row) {
        if (row >= view.control->count) return;
        const auto& cell = view.cells[row];
        auto p = view.plate_types[cell.type];
        auto& state = view.plate[row];
        auto& voxel = view.locations[row].diffusion_voxel;
        const auto local_depth = voxel < 0 ? depth : depth * view.well.section.height_scale(voxel);
        if (local_depth > 0 && state.gap_um > local_depth) state.gap_um = local_depth;
        if (cell.death < 0)
        {
            if (coating.radius_um > 0)
            {
                const auto radius = view.footprints[row].radius();
                p = local_plate(p, coated_fraction(coating, view.frame, view.locations[row].position, radius));
            }
            const auto was_attached = state.attached;
            if (view.footprints)
                view.footprints[row].advance(p.spreading, dt, cell.total_volume, cell.radius, was_attached);
            if (view.extrusion)
            {
                const auto onset = view.extrusion[row].advance(state, p, view.pressure[row], dt, view.seed, epoch, cell.id);
                if (onset >= 0)
                    view.lineage.record_timed(cell.id, lineage_event_kind::live_extrusion, time + onset);
            }
            else
                state.advance(p, dt, view.seed, epoch, cell.id);
            if (was_attached != state.attached) view.adjust_footprint(row);
        }
        auto height = state.gap_um;
        if (p.vertical)
        {
            const auto half = view.axial(row).half_height;
            state.confine(local_depth, half);
            height = state.gap_um + half;
        }
        if (layers && voxel >= 0 && local_depth > 0)
        {
            const auto z = static_cast<unsigned int>(fmin(real(1), height / local_depth) * layers);
            voxel = (z < layers ? z : layers - 1) * plane + static_cast<unsigned int>(voxel) % plane;
        }
    };
    p.field.devices.dispatch(p.cell_scope, resident_blocks(p.work_rows), [&](const ExecutionSpace& space, auto first, auto blocks) {
        const auto begin = static_cast<std::size_t>(first) * resident_block;
        const auto end = begin + static_cast<std::size_t>(blocks) * resident_block;
        Kokkos::parallel_for("plate_attachment", RowRange(space, begin, end), settle);
    });
}

namespace
{
struct discarded_rows
{
    const plate_observation* observations;
    KOKKOS_FUNCTION bool operator()(cell_slot slot) const { return observations[slot].discarded; }
};

// Reuse the exact removal accounting, including bound inventory and
// compensated amounts. The observation uses private destinations. Only
// the lifecycle commit changes the well's cumulative removal ledger.
void capture_cargo(gpu_resident_cells& p, std::span<const std::string> substrates, cell_slot count, wash_receipt& receipt)
{
    const auto view = p.view;
    const auto width = view.chemistry.removed_width();
    if (!width || !count) return;
    for (const auto& name : p.chemical_pool_names) receipt.quantities.push_back("chemical_pool_" + name);
    if (view.intracellular)
        for (const auto& name : substrates) receipt.quantities.push_back("membrane_" + name);
    if (view.chemistry.replication)
    {
        receipt.quantities.emplace_back("dna_nucleotide");
        receipt.quantities.emplace_back("dna_analog");
    }
    const auto columns = receipt.quantities.size();
    if (columns + view.chemistry.flux_width != width || count > receipt.amounts.max_size() / width)
        throw std::length_error("Invalid plate wash cargo layout");
    if (!columns) return;
    receipt.amounts.resize(columns * count);
    constexpr std::size_t batch_bytes = 4 * 1024 * 1024;
    const auto batch = std::min<std::size_t>(count, std::max<std::size_t>(1, batch_bytes / sizeof(double) / width));
    device_buffer<double> staging;
    staging.reserve(batch * width);
    const auto* selected = p.moved_slots;
    auto* scratch = staging.data();
    std::vector<double> host(batch * width);
    for (std::size_t start = 0; start < count; start += batch)
    {
        const auto n = std::min<std::size_t>(count - start, batch);
        fill_bytes(scratch, 0, n * width * sizeof(double));
        Kokkos::parallel_for("wash_inventory", RowRange(ExecutionSpace{}, 0, n), KOKKOS_LAMBDA(std::size_t i) {
            const auto slot = selected[start + i];
            auto ledger = view.chemistry;
            ledger.removed = scratch + i * width;
            ledger.distributed = false;
            ledger.record_removal(slot, view.cells[slot].type, view.intracellular);
        });
        download_span<double>(std::span{host}.first(n * width), {scratch, n * width});
        for (std::size_t i = 0; i < n; ++i)
            std::copy_n(host.data() + i * width, columns, receipt.amounts.data() + (start + i) * columns);
    }
}
}

wash_receipt wash_plate(gpu_resident_cells& p, plate_wash wash, std::span<const std::string> substrates)
{
    wash_receipt receipt;
    const auto count = resident_cell_count(p);
    if (!count) return receipt;
    const auto view = p.view;
    const auto epoch = p.diffusion_epoch;
    device_buffer<plate_observation> observations;
    observations.reserve(count);
    auto* data = observations.data();
    Kokkos::parallel_for("wash_decision", RowRange(ExecutionSpace{}, 0, count), KOKKOS_LAMBDA(std::size_t i) {
        const auto& cell = view.cells[i];
        const auto& plate = view.plate[i];
        const bool discard = plate.discarded(wash, view.seed, epoch, cell.id);
        data[i] = {cell.id, view.lineage.generation(i), plate, cell.death >= 0, discard};
        if (discard) view.cells[i].remove = true;
    });
    select_rows<cell_slot>(nullptr, p.moved_slots, p.moved_count.data(), count, discarded_rows{data});
    receipt.cells.resize(count);
    observations.download(receipt.cells);
    cell_slot removed{};
    download_bytes(&removed, p.moved_count.data(), sizeof(removed));
    if (!removed) return receipt;
    capture_cargo(p, substrates, removed, receipt);
    // A physical withdrawal has no lysis step. Detach relationships and
    // compact with the same owners used by other removals.
    const resident_removals pending{p.moved_slots, p.bin_keys};
    if (p.independent_events)
    {
        resident_index_removals(count, view, pending, p.moved_count.data());
        resident_fill_vacancies(count, view, pending, p.moved_count.data());
    }
    else
        resident_commit_population(view, p.motion, epoch, false, pending, p.moved_count.data());
    auto losses = drain_lineage_events(p);
    if (losses.size() != removed || resident_cell_count(p) != count - removed ||
        !std::all_of(losses.begin(), losses.end(), [](const auto& e) { return e.kind == lineage_event_kind::loss; }))
        throw std::logic_error("Washed population disagrees with the native removal events");
    if (p.refresh_work_rows)
    {
        if (p.columns.paged()) p.columns.resize(count - removed, p.contact_rows);
        schedule_population(p, count - removed, view.capacity);
    }
    p.diffusion_index_dirty = true;
    p.projected_count = 0;
    return receipt;
}
}
