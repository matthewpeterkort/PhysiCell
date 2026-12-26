#pragma once

#include "simulation/mechanics/plate/records.h"
#include "simulation/mechanics/plate/coating.h"
#include "simulation/contracts/slot_column.h"

namespace BioFVM
{
enum class plate_initialization { base, attachment, placement };

class resident_extrusion final : public slot_column<live_extrusion>
{
  public:
    using snapshot_type = extrusion_snapshot;
    static constexpr auto initialization = plate_initialization::base;
    static constexpr bool changes_type = true;

    PC_HOST_DEVICE void seed(cell_slot slot) const { if (enabled()) write(slot) = {}; }
    PC_HOST_DEVICE void on_death(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void inherit(cell_slot from, cell_slot to) const { relocate(from, to); }
    PC_HOST_DEVICE void change_type(cell_slot slot, const plate_parameters* types, unsigned index) const
    {
        if (enabled()) write(slot).change_type(types[index].extrusion);
    }

    PC_HOST_DEVICE real advance(cell_slot slot, plate_attachment& pose, const plate_parameters& p,
                                const real* pressure, real dt, unsigned seed, std::uint64_t epoch, gpu_cell_id id) const
    {
        if (enabled()) return write(slot).advance(pose, p, pressure[slot], dt, seed, epoch, id);
        pose.advance(p, dt, seed, epoch, id);
        return -1;
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.tagged_column(0x45585401u, "live extrusion format", data(), count);
    }

    template<class Download> void capture(snapshot_type& out, cell_slot count, Download download) const
    {
        out.capture(data(), count, download);
    }
};

class resident_plate_attachment final : public slot_column<plate_attachment, bool>
{
    friend struct plate_binding;

  public:
    using snapshot_type = attachment_snapshot;
    static constexpr auto initialization = plate_initialization::attachment;
    static constexpr bool changes_type = false;

    PC_HOST_DEVICE constexpr bool attached(cell_slot slot) const noexcept { return !enabled() || at(slot).attached; }
    PC_HOST_DEVICE constexpr real gap(cell_slot slot) const noexcept { return enabled() ? at(slot).gap_um : 0; }
    PC_HOST_DEVICE void seed(cell_slot slot, const plate_parameters* types, unsigned type) const
    {
        if (enabled()) write(slot) = plate_attachment::seed(types[type]);
    }
    PC_HOST_DEVICE void measure(cell_slot slot, real gap, real attached) const
    {
        if (enabled()) write(slot).measure(gap, attached);
    }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const plate_parameters* types, unsigned type) const
    {
        if (enabled()) write(from).divide(write(to), types[type]);
    }
    PC_HOST_DEVICE void on_death(cell_slot slot, const plate_parameters* types, unsigned type) const
    {
        if (enabled()) write(slot).on_death(types[type]);
    }
    PC_HOST_DEVICE void move(cell_slot slot, const plate_parameters& p, real velocity, real dt,
                             real depth, real half) const
    {
        write(slot).move(p, velocity, dt, depth, half);
    }
    PC_HOST_DEVICE void limit_depth(cell_slot slot, real depth) const
    {
        if (depth > 0 && at(slot).gap_um > depth) write(slot).gap_um = depth;
    }
    PC_HOST_DEVICE real confine(cell_slot slot, real depth, real half) const
    {
        write(slot).confine(depth, half);
        return at(slot).gap_um + half;
    }
    PC_HOST_DEVICE real advance(cell_slot slot, const plate_parameters& p, const resident_extrusion& extrusion,
                                const real* pressure, real dt, unsigned seed, std::uint64_t epoch, gpu_cell_id id) const
    {
        return extrusion.advance(slot, write(slot), p, pressure, dt, seed, epoch, id);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.tagged_column(0x504c5401u, "plate attachment format", data(), count);
    }

    template<class Download> void capture(snapshot_type& out, cell_slot count, Download download) const
    {
        out.vertical = configuration();
        out.capture(data(), count, download);
    }
};

class resident_footprints final : public slot_column<cell_footprint>
{
  public:
    using snapshot_type = footprint_snapshot;
    static constexpr auto initialization = plate_initialization::placement;
    static constexpr bool changes_type = true;

    PC_HOST_DEVICE constexpr real area(cell_slot slot) const noexcept { return enabled() ? at(slot).area : 0; }
    PC_HOST_DEVICE constexpr real traction(cell_slot slot) const noexcept { return enabled() ? at(slot).traction : 0; }
    PC_HOST_DEVICE real radius(cell_slot slot, real fallback) const noexcept { return enabled() ? at(slot).radius() : fallback; }

    template<class Cell, class Environment>
    PC_HOST_DEVICE void place(cell_slot slot, const Cell& cell, const resident_plate_attachment& plate,
                              const Environment& env, const position_frame& frame, const coordinate* position) const
    {
        measure(slot, cell, plate, env, frame, position, 0, -1);
    }

    template<class Cell, class Environment>
    PC_HOST_DEVICE void measure(cell_slot slot, const Cell& cell, const resident_plate_attachment& plate,
                                const Environment& env, const position_frame& frame, const coordinate* position,
                                real area, real traction) const
    {
        if (!enabled()) return;
        write(slot) = seed_cell_footprint(env.types[cell.type].spreading, cell.volume.total_volume, cell.volume.radius,
            plate.attached(slot), area, env.coating, frame, position, traction);
    }

    template<class Cell>
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const Cell& parent,
                               const plate_parameters* types, bool attached) const
    {
        if (enabled()) write(from).divide(write(to), types[parent.type].spreading,
                                      parent.volume.total_volume, parent.volume.radius, attached);
    }

    template<class Cell>
    PC_HOST_DEVICE void adjust(cell_slot slot, const Cell& cell, const plate_parameters* types, bool attached) const
    {
        if (enabled()) write(slot).adjust(types[cell.type].spreading, cell.volume.total_volume, cell.volume.radius,
                                     attached && cell.death < 0);
    }

    template<class Cell>
    PC_HOST_DEVICE void advance(cell_slot slot, const Cell& cell, const spreading_parameters& p,
                                real dt, bool attached) const
    {
        if (enabled()) write(slot).advance(p, dt, cell.volume.total_volume, cell.volume.radius, attached);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (enabled()) stream.tagged_column(0x41524501u, "cell footprint format", data(), count);
    }

    template<class Download>
    void capture(snapshot_type& out, cell_slot count, coating_disk coating, Download download) const
    {
        out.coating = coating;
        out.capture(data(), count, download);
    }
};
}
