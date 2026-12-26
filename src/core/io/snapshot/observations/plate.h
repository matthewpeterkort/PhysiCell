#pragma once

#include "io/snapshot/observations/context.h"
#include "simulation/mechanics/plate/coating.h"

namespace PhysiCell
{
struct position_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        visit([](auto) { return "position"; }, "microns", 3, Sharing::dense,
              [&](const Snapshot_Row& row, std::size_t axis) {
                  const auto& frame = schema.snapshot;
                  if (row.representative) return decltype(frame.records.frame.world(0, 0)){};
                  return axis == 2 && frame.plate.vertical ? row.axial.center :
                      frame.records.frame.world(frame.records.locations[row.record].position[axis], axis);
              });
    }
};

struct plate_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& frame = schema.snapshot;
        const auto scalar = [&](const char* name, const char* units, auto read) {
            visit([name](auto) { return name; }, units, 1, Sharing::projected,
                  [read](const Snapshot_Row& row, std::size_t) { return read(row); });
        };
        if (frame.plate.tracked)
        {
            const auto& poses = frame.plate.rows;
            scalar("plate_gap_um", "micron", [&](const auto& r) { return poses[r.record].gap_um; });
            scalar("plate_attached", "none", [&](const auto& r) { return poses[r.record].attached; });
            scalar("plate_floor_contact", "none", [&](const auto& r) { return poses[r.record].gap_um == 0; });
            if (frame.plate.vertical)
                scalar("plate_half_height_um", "micron", [](const auto& r) { return r.axial.half_height; });
            if (frame.extrusion.tracked)
                scalar("extrusion_remaining_um", "micron",
                       [&](const auto& r) { return frame.extrusion.rows[r.record].remaining_um; });
        }
        if (!frame.footprints.tracked) return;
        const auto& disks = frame.footprints.rows;
        scalar("plate_area_um2", "micron^2", [&](const auto& r) { return disks[r.record].area; });
        scalar("plate_height_um", "micron", [&](const auto& r) {
            const auto area = disks[r.record].area;
            return area > 0 ? double(frame.cell(r.record).phenotype.total) / area : 0;
        });
        scalar("mechanical_radius_um", "micron", [&](const auto& r) { return disks[r.record].radius(); });
        scalar("plate_traction_pN", "pN", [&](const auto& r) { return disks[r.record].traction; });
        if (frame.footprints.coating.radius_um > 0)
            scalar("plate_coated_fraction", "none", [&](const auto& r) {
                return BioFVM::coated_fraction(frame.footprints.coating, frame.records.frame,
                                               frame.records.locations[r.record].position, disks[r.record].radius());
            });
    }
};

struct sheet_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& sheet = schema.snapshot.sheet;
        if (!sheet.tracked) return;
        const auto scalar = [&](const char* name, const char* units, auto read) {
            visit([name](auto) { return name; }, units, 1, Sharing::projected,
                  [&, read](const Snapshot_Row& row, std::size_t) { return read(sheet.rows[row.record]); });
        };
        const auto force = [&](const char* name, auto read) {
            visit([name](auto) { return name; }, "pN", 2, Sharing::projected,
                  [&, read](const Snapshot_Row& row, std::size_t axis) {
                      const auto vector = read(sheet.rows[row.record]);
                      return axis ? vector.y : vector.x;
                  });
        };
        scalar("sheet_area_um2", "micron^2", [](const auto& c) { return c.boundary.area; });
        scalar("sheet_perimeter_um", "micron", [](const auto& c) { return c.boundary.perimeter; });
        scalar("sheet_free_edge_um", "micron", [](const auto& c) { return c.boundary.free_length; });
        scalar("sheet_neighbors", "cells", [](const auto& c) { return c.boundary.contacts; });
        force("sheet_elastic_force_pN", [](const auto& c) { return c.elastic_pN; });
        force("sheet_edge_drive_pN", [](const auto& c) { return c.propulsion_pN; });
        visit([](auto) { return "sheet_step_velocity_um_min"; }, "micron/min", 2, Sharing::projected,
              [&](const Snapshot_Row& row, std::size_t axis) {
                  return schema.snapshot.cell(row.record).kinematics.previous_velocity[axis];
              });
        if (sheet.basal_fibers)
        {
            scalar("sheet_fiber_recruitment", "none", [](const auto& c) { return c.fibers.recruitment; });
            scalar("sheet_edge_load_pN", "pN", [](const auto& c) { return c.fibers.edge_load_pN; });
            force("sheet_crawl_force_pN", [](const auto& c) { return c.fibers.crawl_pN; });
            scalar("sheet_aligned_load_pN", "pN", [](const auto& c) { return c.fibers.aligned_pN; });
            scalar("sheet_isotropic_load_pN", "pN", [](const auto& c) { return c.fibers.isotropic_pN; });
            force("sheet_substrate_reaction_pN", [](const auto& c) { return c.substrate_reaction_pN; });
        }
        if (sheet.anchorage)
        {
            scalar("sheet_local_area_um2", "micron^2", [](const auto& c) { return c.local_area_um2; });
            scalar("sheet_drag_pN_min_per_um", "pN min/micron", [](const auto& c) { return c.drag_pN_min_per_um; });
        }
    }
};
}
