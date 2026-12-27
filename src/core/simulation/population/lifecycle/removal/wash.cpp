#include "simulation/population/lifecycle/removal/wash.h"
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
    const auto epoch = p.clocks.diffusion_epoch;
    const auto fill = p.execution.field.liquid.capture();
    const auto depth = fill.volume_ml ? real(fill.depth_um()) :
        p.history.axial() ? real(p.execution.motion.diffusion_grid.spacing[2]) : real(0);
    if (p.history.axial()) p.view.environment.axial_depth = depth;
    const auto view = p.view;
    const auto layers = p.sample_clearance ? p.execution.field.p.nz : 0;
    const auto plane = p.execution.field.p.nx * p.execution.field.p.ny;
    if (layers) p.keys.reset();
    const auto settle = KOKKOS_LAMBDA(std::size_t row) {
        if (row >= view.runtime.control->count) return;
        const auto& cell = view.cells[row];
        auto& voxel = view.kinematics.location(row).diffusion_voxel;
        const auto local_depth = voxel < 0 ? depth : depth * view.environment.well.section.height_scale(voxel);
        view.plate.limit_depth(row, local_depth);
        if (cell.death < 0)
        {
            const auto& type = view.environment.types[cell.type];
            const auto strain = view.rule_value(row, resident_behavior::contractile_strain, 0,
                                                type.spreading.contractile_strain);
            auto parameters = view.environment.local(type, view.kinematics.frame(), view.kinematics.location(row).position,
                                                      view.mechanical_radius(row), strain);
            const auto was_attached = view.plate.attached(row);
            if (was_attached)
                view.fiber_turnover.advance(row, parameters.spreading, dt, view.runtime.seed, epoch, cell.id);
            view.footprints.advance(row, cell, parameters.spreading, dt, was_attached);
            const auto onset = view.plate.advance(row, parameters, view.extrusion, view.kinematics.pressure_values(),
                                                  dt, view.runtime.seed, epoch, cell.id);
            if (onset >= 0)
                view.lineage.record_timed(cell.id, lineage_event_kind::live_extrusion, time + onset);
            if (was_attached != view.plate.attached(row))
            {
                if (was_attached) view.fiber_turnover.release(row);
                view.adjust_footprint(row);
            }
        }
        const auto height = view.environment.types[cell.type].vertical ?
            view.plate.confine(row, local_depth, view.axial(row).half_height) : view.plate.gap(row);
        if (layers && voxel >= 0 && local_depth > 0)
        {
            const auto z = static_cast<unsigned int>(fmin(real(1), height / local_depth) * layers);
            voxel = (z < layers ? z : layers - 1) * plane + static_cast<unsigned int>(voxel) % plane;
        }
    };
    p.execution.field.devices.dispatch(p.execution.cell_scope, resident_blocks(p.execution.work_rows), [&](const ExecutionSpace& space, auto first, auto blocks) {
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
    const auto width = view.chemistry.persistent.removal_ledger.columns();
    if (!width || !count) return;
    for (const auto& name : p.pools.names) receipt.quantities.push_back("chemical_pool_" + name);
    if (view.intracellular)
        for (const auto& name : substrates) receipt.quantities.push_back("membrane_" + name);
    if (view.chemistry.persistent.replication.enabled())
    {
        receipt.quantities.emplace_back("dna_nucleotide");
        receipt.quantities.emplace_back("dna_analog");
    }
    const auto columns = receipt.quantities.size();
    if (columns + view.chemistry.persistent.fluxes.columns() != width || count > receipt.amounts.max_size() / width)
        throw std::length_error("Invalid plate wash cargo layout");
    if (!columns) return;
    receipt.amounts.resize(columns * count);
    constexpr std::size_t batch_bytes = 4 * 1024 * 1024;
    const auto batch = std::min<std::size_t>(count, std::max<std::size_t>(1, batch_bytes / sizeof(double) / width));
    device_buffer<double> staging;
    staging.reserve(batch * width);
    const auto* selected = p.keys.moved_slots;
    auto* scratch = staging.data();
    std::vector<double> host(batch * width);
    for (std::size_t start = 0; start < count; start += batch)
    {
        const auto n = std::min<std::size_t>(count - start, batch);
        fill_bytes(scratch, 0, n * width * sizeof(double));
        Kokkos::parallel_for("wash_inventory", RowRange(ExecutionSpace{}, 0, n), KOKKOS_LAMBDA(std::size_t i) {
            const auto slot = selected[start + i];
            view.chemistry.record_removal(slot, view.cells[slot].type, view.intracellular,
                                          {scratch + i * width, false});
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
    const auto epoch = p.clocks.diffusion_epoch;
    device_buffer<plate_observation> observations;
    observations.reserve(count);
    auto* data = observations.data();
    Kokkos::parallel_for("wash_decision", RowRange(ExecutionSpace{}, 0, count), KOKKOS_LAMBDA(std::size_t i) {
        const auto& cell = view.cells[i];
        const auto& plate = view.plate.at(i);
        const bool discard = plate.discarded(wash, view.runtime.seed, epoch, cell.id);
        data[i] = {cell.id, view.lineage.generation(i), plate, cell.death >= 0, discard};
        if (discard) view.cells[i].remove = true;
    });
    select_rows<cell_slot>(nullptr, p.keys.moved_slots, p.keys.moved_count.data(), count, discarded_rows{data});
    receipt.cells.resize(count);
    observations.download(receipt.cells);
    const auto removed = read_scalar(p.keys.moved_count.data());
    if (!removed) return receipt;
    capture_cargo(p, substrates, removed, receipt);
    // A physical withdrawal has no lysis step. Detach relationships and
    // compact with the same owners used by other removals.
    const auto pending = p.keys.removals();
    if (p.independent_events)
    {
        resident_index_removals(count, view, pending, p.keys.moved_count.data());
        resident_fill_vacancies(count, view, pending, p.keys.moved_count.data());
    }
    else
        resident_commit_population(view, p.execution.motion, epoch, false, pending, p.keys.moved_count.data());
    auto losses = drain_lineage_events(p);
    if (losses.size() != removed || resident_cell_count(p) != count - removed ||
        !std::all_of(losses.begin(), losses.end(), [](const auto& e) { return e.kind == lineage_event_kind::loss; }))
        throw std::logic_error("Washed population disagrees with the native removal events");
    if (p.execution.refresh_work_rows)
    {
        if (p.execution.columns.paged()) p.execution.columns.resize(count - removed, p.history.rows());
        p.execution.schedule(count - removed, view.runtime.capacity);
    }
    p.keys.reset();
    p.projection.invalidate();
    return receipt;
}
}
