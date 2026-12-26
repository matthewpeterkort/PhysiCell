#pragma once

#include "io/snapshot/observations/context.h"
#include "io/snapshot/snapshot_projection.h"
#include "simulation/cell/model/phenotype.h"

namespace PhysiCell
{
struct identity_observations
{
    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "ID"; }, "none", 1, Sharing::dense, [](const Snapshot_Row& row, unsigned) {
            return row.representative ? BioFVM::real{} : snapshot_id_matrix_value(row.schema.snapshot.id(row.record));
        });
    }
};

struct observed_phase
{
    const BioFVM::resident_cell& cell;
    bool dead;
    int death;
    const Cycle_Model& model;
    const Cycle_Data& data;
    unsigned phase;

    explicit observed_phase(const Snapshot_Row& row)
        : cell(row.schema.snapshot.cell(row.record)), dead(cell.death >= 0),
          death(dead ? cell.death : row.phenotype->death.current_death_model_index),
          model(dead ? row.phenotype->death.model(death) : *row.phenotype->cycle.pCycle_Model),
          data(dead ? model.data : row.phenotype->cycle.data),
          phase(cell.phase - (dead ? row.types[cell.type].deaths[death].first_phase : row.types[cell.type].live_phase))
    {}

    double exit_rate(const Snapshot_Row& row) const
    {
        const auto rate = model.phase_links[phase].empty() ? 0.0 : data.exit_rate(phase);
        return dead ? rate : row.resolve(BioFVM::resident_behavior::cycle_entry, phase, rate);
    }
};

struct cycle_observations
{
    static double elapsed(const Snapshot_Row& row, unsigned) { return row.schema.snapshot.cell(row.record).elapsed; }

    template<class Visit> static void describe(const Snapshot_Schema&, Visit visit)
    {
        visit([](auto) { return "cell_type"; }, "none", 1, Sharing::dense,
              [](const Snapshot_Row& row, unsigned) { return row.definition_id; });
        visit([](auto) { return "cycle_model"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& row, unsigned) { return observed_phase(row).model.code; });
        visit([](auto) { return "current_phase"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& row, unsigned) {
                  const observed_phase cycle(row);
                  return cycle.model.phases[cycle.phase].code;
              });
        visit([](auto) { return "elapsed_time_in_phase"; }, "min", 1, Sharing::projected, elapsed);
    }
};

struct death_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        visit([](auto) { return "current_cycle_phase_exit_rate"; }, "1/min", 1, Sharing::projected,
              [](const Snapshot_Row& row, unsigned) { return observed_phase(row).exit_rate(row); });
        if (schema.format == Snapshot_Format::legacy)
            visit([](auto) { return "elapsed_time_in_phase"; }, "min", 1, Sharing::projected, cycle_observations::elapsed);
        visit([](auto) { return "dead"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& row, unsigned) { return row.schema.snapshot.cell(row.record).death >= 0; });
        visit([](auto) { return "current_death_model"; }, "none", 1, Sharing::projected,
              [](const Snapshot_Row& row, unsigned) { return observed_phase(row).death; });
        if (schema.death_count > BioFVM::resident_death_models)
            throw std::length_error("Too many death rates in snapshot");
        visit([](auto) { return "death_rates"; }, "1/min", schema.death_count, Sharing::imported,
              [](const Snapshot_Row& row, std::size_t model) {
                  return row.schema.snapshot.cell(row.record).death_rates[model];
              });
    }
};
}
