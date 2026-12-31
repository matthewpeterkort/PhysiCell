#pragma once

#include "io/snapshot/observations/scalars.h"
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
            const auto pose = member_scalars(visit, frame.plate.rows);
            pose("plate_gap_um", "micron", &BioFVM::plate_attachment::gap_um);
            pose("plate_attached", "none", &BioFVM::plate_attachment::attached);
            scalar("plate_floor_contact", "none", [&](const auto& r) { return frame.plate.rows[r.record].gap_um == 0; });
            if (frame.plate.vertical)
                scalar("plate_half_height_um", "micron", [](const auto& r) { return r.axial.half_height; });
            if (frame.extrusion.tracked)
                member_scalars(visit, frame.extrusion.rows)("extrusion_remaining_um", "micron",
                                                             &BioFVM::live_extrusion::remaining_um);
        }
        if (!frame.footprints.tracked) return;
        const auto& disks = frame.footprints.rows;
        const auto disk = member_scalars(visit, disks);
        disk("plate_area_um2", "micron^2", &BioFVM::cell_footprint::area);
        scalar("plate_height_um", "micron", [&](const auto& r) {
            const auto area = disks[r.record].area;
            return area > 0 ? double(frame.cell(r.record).phenotype.total) / area : 0;
        });
        scalar("mechanical_radius_um", "micron", [&](const auto& r) { return disks[r.record].radius(); });
        disk("plate_traction_pN", "pN", &BioFVM::cell_footprint::traction);
        if (schema.regulated_strain)
            scalar("plate_contractile_strain", "none", [](const Snapshot_Row& r) {
                return r.resolve(BioFVM::resident_behavior::contractile_strain, 0,
                                 r.phenotype->plate.spreading.contractile_strain);
            });
        if (frame.footprints.coating.radius_um > 0)
            scalar("plate_coated_fraction", "none", [&](const auto& r) {
                return BioFVM::coated_fraction(frame.footprints.coating, frame.records.frame,
                                               frame.records.locations[r.record].position, disks[r.record].radius());
            });
        if (frame.fiber_turnover.tracked)
            scalar("plate_fibers_assembled", "none", [&](const auto& r) {
                return double(frame.fiber_turnover.rows[r.record].assembled);
            });
    }
};

struct sheet_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& sheet = schema.snapshot.sheet;
        if (!sheet.tracked) return;
        const auto scalar = member_scalars(visit, sheet.rows);
        const auto force = [&](const char* name, auto read) {
            visit([name](auto) { return name; }, "pN", 2, Sharing::projected,
                  [&, read](const Snapshot_Row& row, std::size_t axis) {
                      const auto vector = read(row.record);
                      return axis ? vector.y : vector.x;
                  });
        };
        scalar("sheet_area_um2", "micron^2", [](const auto& c) { return c.boundary.area; });
        scalar("sheet_perimeter_um", "micron", [](const auto& c) { return c.boundary.perimeter; });
        scalar("sheet_free_edge_um", "micron", [](const auto& c) { return c.boundary.free_length; });
        scalar("sheet_neighbors", "cells", [](const auto& c) { return c.boundary.contacts; });
        if (schema.snapshot.rule_state.tracks({BioFVM::resident_behavior::cortical_tension, 0}))
            visit([](auto) { return "sheet_cortical_tension_pN"; }, "pN", 1, Sharing::projected,
                  [](const Snapshot_Row& row, std::size_t) {
                      return row.resolve(BioFVM::resident_behavior::cortical_tension, 0, 0);
                  });
        if (schema.snapshot.rule_state.tracks({BioFVM::resident_behavior::active_area_tension, 0}))
            visit([](auto) { return "sheet_active_area_tension_pN_per_um"; }, "pN/micron", 1, Sharing::projected,
                  [](const Snapshot_Row& row, std::size_t) {
                      return row.resolve(BioFVM::resident_behavior::active_area_tension, 0, 0);
                  });
        force("sheet_elastic_force_pN", [&](auto i) { return sheet.rows[i].elastic_pN; });
        if (sheet.nuclear_pN.tracked)
            force("sheet_nuclear_repulsion_pN", [&](auto i) { return sheet.nuclear_pN.rows[i]; });
        force("sheet_edge_drive_pN", [&](auto i) { return sheet.rows[i].propulsion_pN; });
        visit([](auto) { return "sheet_step_velocity_um_min"; }, "micron/min", 2, Sharing::projected,
              [&](const Snapshot_Row& row, std::size_t axis) {
                  return schema.snapshot.cell(row.record).kinematics.previous_velocity[axis];
              });
        if (sheet.basal_fibers)
        {
            if (schema.snapshot.rule_state.tracks({BioFVM::resident_behavior::fiber_alignment_fraction, 0}))
                visit([](auto) { return "sheet_fiber_alignment_fraction"; }, "none", 1, Sharing::projected,
                      [](const Snapshot_Row& row, std::size_t) {
                          return row.resolve(BioFVM::resident_behavior::fiber_alignment_fraction, 0, 0);
                      });
            scalar("sheet_fiber_recruitment", "none", [](const auto& c) { return c.fibers.recruitment; });
            scalar("sheet_edge_load_pN", "pN", [](const auto& c) { return c.fibers.edge_load_pN; });
            force("sheet_crawl_force_pN", [&](auto i) { return sheet.rows[i].fibers.crawl_pN; });
            scalar("sheet_aligned_load_pN", "pN", [](const auto& c) { return c.fibers.aligned_pN; });
            scalar("sheet_isotropic_load_pN", "pN", [](const auto& c) { return c.fibers.isotropic_pN; });
            force("sheet_substrate_reaction_pN", [&](auto i) { return sheet.rows[i].substrate_reaction_pN; });
        }
        if (sheet.local_area)
            scalar("sheet_local_area_um2", "micron^2", [](const auto& c) { return c.local_area_um2; });
        if (sheet.anchorage)
            scalar("sheet_drag_pN_min_per_um", "pN min/micron", [](const auto& c) { return c.drag_pN_min_per_um; });
        if (sheet.shape_guidance)
            visit([](auto) { return "sheet_fiber_axis"; }, "none", 2, Sharing::projected,
                  [&](const Snapshot_Row& row, std::size_t axis) {
                      const auto& direction = sheet.rows[row.record].fiber_axis;
                      return axis ? direction.y : direction.x;
                  });
        if (sheet.sites.width())
        {
            visit([](auto) { return "sheet_pole_offsets_um"; }, "micron", sheet.sites.width(), Sharing::projected,
                  [&](const Snapshot_Row& row, std::size_t k) { return sheet.sites.offset(row.record, k); });
            visit([](auto) { return "sheet_pole_forces_pN"; }, "pN", sheet.sites.width(), Sharing::projected,
                  [&](const Snapshot_Row& row, std::size_t k) { return sheet.sites.force(row.record, k); });
        }
    }
};
}
