#pragma once

#include "simulation/mechanics/plate/records.h"
#include "simulation/mechanics/plate/coating.h"
#include "simulation/cell/types.h"

namespace BioFVM
{
enum class plate_initialization { base, attachment, placement };

class resident_extrusion
{
    friend struct extrusion_binding;
    live_extrusion* strokes{};

  public:
    using snapshot_type = extrusion_snapshot;
    static constexpr auto initialization = plate_initialization::base;
    static constexpr bool changes_type = true;

    PC_HOST_DEVICE bool enabled() const { return strokes != nullptr; }
    PC_HOST_DEVICE void seed(cell_slot slot) const { if (strokes) strokes[slot] = {}; }
    PC_HOST_DEVICE void on_death(cell_slot slot) const { seed(slot); }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (strokes) strokes[to] = strokes[from]; }
    PC_HOST_DEVICE void inherit(cell_slot from, cell_slot to) const { relocate(from, to); }
    PC_HOST_DEVICE void change_type(cell_slot slot, const plate_parameters* types, unsigned index) const
    {
        if (strokes) strokes[slot].change_type(types[index].extrusion);
    }

    PC_HOST_DEVICE real advance(cell_slot slot, plate_attachment& pose, const plate_parameters& p,
                                const real* pressure, real dt, unsigned seed, std::uint64_t epoch, gpu_cell_id id) const
    {
        if (strokes) return strokes[slot].advance(pose, p, pressure[slot], dt, seed, epoch, id);
        pose.advance(p, dt, seed, epoch, id);
        return -1;
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (strokes) stream.tagged_column(0x45585401u, "live extrusion format", strokes, count);
    }

    template<class Download> void capture(snapshot_type& out, cell_slot count, Download download) const
    {
        out.capture(strokes, count, download);
    }
};

class resident_plate_attachment
{
    friend struct plate_binding;
    plate_attachment* poses{};
    bool vertical{};

  public:
    using snapshot_type = attachment_snapshot;
    static constexpr auto initialization = plate_initialization::attachment;
    static constexpr bool changes_type = false;

    PC_HOST_DEVICE bool enabled() const { return poses != nullptr; }
    PC_HOST_DEVICE bool attached(cell_slot slot) const { return !poses || poses[slot].attached; }
    PC_HOST_DEVICE real gap(cell_slot slot) const { return poses ? poses[slot].gap_um : 0; }
    PC_HOST_DEVICE const plate_attachment& at(cell_slot slot) const { return poses[slot]; }
    PC_HOST_DEVICE void seed(cell_slot slot, const plate_parameters* types, unsigned type) const
    {
        if (poses) poses[slot] = plate_attachment::seed(types[type]);
    }
    PC_HOST_DEVICE void measure(cell_slot slot, real gap, real attached) const
    {
        if (poses) poses[slot].measure(gap, attached);
    }
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const plate_parameters* types, unsigned type) const
    {
        if (poses) poses[from].divide(poses[to], types[type]);
    }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (poses) poses[to] = poses[from]; }
    PC_HOST_DEVICE void on_death(cell_slot slot, const plate_parameters* types, unsigned type) const
    {
        if (poses) poses[slot].on_death(types[type]);
    }
    PC_HOST_DEVICE void move(cell_slot slot, const plate_parameters& p, real velocity, real dt,
                             real depth, real half) const
    {
        poses[slot].move(p, velocity, dt, depth, half);
    }
    PC_HOST_DEVICE void limit_depth(cell_slot slot, real depth) const
    {
        if (depth > 0 && poses[slot].gap_um > depth) poses[slot].gap_um = depth;
    }
    PC_HOST_DEVICE real confine(cell_slot slot, real depth, real half) const
    {
        poses[slot].confine(depth, half);
        return poses[slot].gap_um + half;
    }
    PC_HOST_DEVICE real advance(cell_slot slot, const plate_parameters& p, const resident_extrusion& extrusion,
                                const real* pressure, real dt, unsigned seed, std::uint64_t epoch, gpu_cell_id id) const
    {
        return extrusion.advance(slot, poses[slot], p, pressure, dt, seed, epoch, id);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (poses) stream.tagged_column(0x504c5401u, "plate attachment format", poses, count);
    }

    template<class Download> void capture(snapshot_type& out, cell_slot count, Download download) const
    {
        out.vertical = vertical;
        out.capture(poses, count, download);
    }
};

class resident_footprints
{
    friend struct footprints_binding;
    cell_footprint* disks{};

  public:
    using snapshot_type = footprint_snapshot;
    static constexpr auto initialization = plate_initialization::placement;
    static constexpr bool changes_type = true;

    PC_HOST_DEVICE bool enabled() const { return disks != nullptr; }
    PC_HOST_DEVICE real area(cell_slot slot) const { return disks ? disks[slot].area : 0; }
    PC_HOST_DEVICE real traction(cell_slot slot) const { return disks ? disks[slot].traction : 0; }
    PC_HOST_DEVICE real radius(cell_slot slot, real fallback) const { return disks ? disks[slot].radius() : fallback; }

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
        if (!disks) return;
        disks[slot] = seed_cell_footprint(env.types[cell.type].spreading, cell.volume.total_volume, cell.volume.radius,
            plate.attached(slot), area, env.coating, frame, position, traction);
    }

    template<class Cell>
    PC_HOST_DEVICE void divide(cell_slot from, cell_slot to, const Cell& parent,
                               const plate_parameters* types, bool attached) const
    {
        if (disks) disks[from].divide(disks[to], types[parent.type].spreading,
                                      parent.volume.total_volume, parent.volume.radius, attached);
    }
    PC_HOST_DEVICE void relocate(cell_slot from, cell_slot to) const { if (disks) disks[to] = disks[from]; }

    template<class Cell>
    PC_HOST_DEVICE void adjust(cell_slot slot, const Cell& cell, const plate_parameters* types, bool attached) const
    {
        if (disks) disks[slot].adjust(types[cell.type].spreading, cell.volume.total_volume, cell.volume.radius,
                                     attached && cell.death < 0);
    }

    template<class Cell>
    PC_HOST_DEVICE void advance(cell_slot slot, const Cell& cell, const spreading_parameters& p,
                                real dt, bool attached) const
    {
        if (disks) disks[slot].advance(p, dt, cell.volume.total_volume, cell.volume.radius, attached);
    }

    template<class Stream> void checkpoint(Stream& stream, cell_slot count) const
    {
        if (disks) stream.tagged_column(0x41524501u, "cell footprint format", disks, count);
    }

    template<class Download>
    void capture(snapshot_type& out, cell_slot count, coating_disk coating, Download download) const
    {
        out.coating = coating;
        out.capture(disks, count, download);
    }
};
}
