#pragma once

#include "io/snapshot/observations/context.h"
#include "io/snapshot/snapshot_projection.h"
#include "simulation/cell/model/phenotype.h"

namespace PhysiCell
{
struct total_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "total_volume"; }, "cubic microns", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.total;
        });
    }
};

struct components_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "nuclear_volume"; }, "cubic microns", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.nuclear;
        });
        visit([](auto) { return "cytoplasmic_volume"; }, "cubic microns", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return r.initial ? r.phenotype->volume.cytoplasmic : double(p.total) - p.nuclear;
        });
        visit([](auto) { return "fluid_fraction"; }, "none", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return r.initial ? r.phenotype->volume.fluid_fraction : p.fluid / (double(p.total) + 1e-16);
        });
        visit([](auto) { return "calcified_fraction"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.calcified;
        });
    }
};

struct motion_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "polarity"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return r.types[c.volume.geometry_type].polarity;
        });
        visit([](auto) { return "velocity"; }, "micron/min", 3, Sharing::shareable,
              [](const Snapshot_Row&, unsigned int) {
            return 0.0;
        });
        visit([](auto) { return "pressure"; }, "none", 1, Sharing::imported,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.kinematics.pressure;
        });
    }
};

struct nuclei_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "number_of_nuclei"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return double(c.volume.nuclei);
        });
    }
};

struct geometry_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "cytoplasmic_biomass_change_rate"; }, "1/min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.cytoplasmic_rate;
        });
        visit([](auto) { return "nuclear_biomass_change_rate"; }, "1/min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.nuclear_rate;
        });
        visit([](auto) { return "fluid_change_rate"; }, "1/min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.fluid_rate;
        });
        visit([](auto) { return "calcification_rate"; }, "1/min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.calcification_rate;
        });
        visit([](auto) { return "target_solid_cytoplasmic"; }, "cubic microns", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.volume.cytoplasmic_target;
        });
        visit([](auto) { return "target_solid_nuclear"; }, "cubic microns", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.target_nuclear;
        });
        visit([](auto) { return "target_fluid_fraction"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return p.target_fluid;
        });
        visit([](auto) { return "radius"; }, "microns", 1, Sharing::dense,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.volume.radius;
        });
        visit([](auto) { return "nuclear_radius"; }, "microns", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return radius_from_volume(p.nuclear);
        });
        visit([](auto) { return "surface_area"; }, "square microns", 1, Sharing::shared_volume,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& p = r.schema.snapshot.cell(r.record).phenotype;
            return double(p.total) / radius_from_volume(p.total) * 3.0;
        });
    }
};

struct motility_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        using BioFVM::resident_behavior;
        visit([](auto) { return "is_motile"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            const auto& m = r.phenotype->motility;
            return m.is_motile && c.death < 0;
        });
        visit([](auto) { return "persistence_time"; }, "min", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& m = r.phenotype->motility;
            return r.resolve(resident_behavior::persistence_time, 0, m.persistence_time);
        });
        visit([](auto) { return "migration_speed"; }, "micron/min", 1, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.kinematics.speed;
        });
        if (schema.speed_fraction)
            visit([](auto) { return "migration_speed_fraction"; }, "none", 1, Sharing::shareable,
                  [](const Snapshot_Row& r, unsigned int) {
                return r.resolve(resident_behavior::migration_speed_fraction, 0, 1.0);
            });
        visit([](auto) { return "migration_bias_direction"; }, "none", 3, Sharing::projected,
              [](const Snapshot_Row& r, unsigned int i) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.kinematics.bias_direction[i];
        });
        visit([](auto) { return "migration_bias"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& m = r.phenotype->motility;
            return r.resolve(resident_behavior::migration_bias, 0, m.migration_bias);
        });
        visit([](auto) { return "motility_vector"; }, "micron/min", 3, Sharing::imported,
              [](const Snapshot_Row& r, unsigned int i) {
            const auto& c = r.schema.snapshot.cell(r.record);
            return c.kinematics.motility[i];
        });
        visit([](auto) { return "chemotaxis_index"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& m = r.phenotype->motility;
            return m.chemotaxis_index;
        });
        visit([](auto) { return "chemotaxis_direction"; }, "none", 1, Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int) {
            const auto& m = r.phenotype->motility;
            return m.chemotaxis_direction;
        });
        visit([](auto) { return "chemotactic_sensitivities"; }, "none", schema.fields.size(), Sharing::shareable,
              [](const Snapshot_Row& r, unsigned int i) {
            const auto& m = r.phenotype->motility;
            return r.resolve(resident_behavior::chemotaxis, i, m.chemotactic_sensitivities[i]);
        });
    }
};

}
