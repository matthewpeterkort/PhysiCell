#pragma once

#include "io/snapshot/observations/scalars.h"
#include "simulation/cell/model/phenotype.h"

#include <array>

namespace PhysiCell
{
struct exchange_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        using BioFVM::real;
        using BioFVM::resident_behavior;
        const auto& snapshot = schema.snapshot;
        const auto width = schema.fields.size();
        const auto profile = [&](const Snapshot_Row& row) {
            return row.initial ? nullptr : snapshot.substrates.exchange(snapshot.cell(row.record).substrate_profile, width);
        };
        const auto dead = [&](const Snapshot_Row& row) { return snapshot.cell(row.record).death >= 0; };
        visit([](auto) { return "secretion_rates"; }, "1/min", width, Sharing::projected,
              [&](const Snapshot_Row& row, std::size_t s) {
                  const auto& columns = snapshot.secretion.columns;
                  if (!columns.empty() && !columns[s].empty()) return columns[s][row.record];
                  return dead(row) ? real(0) : real(row.phenotype->secretion.secretion_rates[s]);
              });
        visit([](auto) { return "uptake_rates"; }, "1/min", width, Sharing::projected,
              [&](const Snapshot_Row& row, std::size_t s) {
                  const auto* rates = profile(row);
                  const double uptake = rates ? double(rates[s].uptake) : row.phenotype->secretion.uptake_rates[s];
                  return row.resolve(resident_behavior::uptake, s, dead(row) ? uptake * 0.10 : uptake);
              });
        visit([](auto) { return "saturation_densities"; }, "stuff/cubic micron", width, Sharing::shareable,
              [&](const Snapshot_Row& row, std::size_t s) {
                  const auto* rates = profile(row);
                  return row.resolve(resident_behavior::secretion_target, s,
                      rates ? double(rates[s].saturation) : row.phenotype->secretion.saturation_densities[s]);
              });
        visit([](auto) { return "net_export_rates"; }, "stuff/min", width, Sharing::projected,
              [&](const Snapshot_Row& row, std::size_t s) {
                  const auto* rates = profile(row);
                  return row.resolve(resident_behavior::export_rate, s,
                      dead(row) ? 0.0 : rates ? double(rates[s].export_rate) : row.phenotype->secretion.net_export_rates[s]);
              });
        visit([](auto) { return "internalized_total_substrates"; }, "stuff", width, Sharing::shareable,
              [&](const Snapshot_Row& row, std::size_t s) {
                  const auto& amounts = snapshot.internalized.amounts;
                  return amounts.empty() ? real(0) : amounts[row.record * width + s];
              });
        const auto fraction = [&](auto name, const auto& values) {
            visit(name, "none", width, Sharing::shareable, [&](const Snapshot_Row& row, std::size_t s) {
                const auto index = snapshot.cell(row.record).type * width + s;
                return index < values.size() ? values[index] : real(0);
            });
        };
        fraction([](auto) { return "fraction_released_at_death"; }, snapshot.intracellular.release);
        fraction([](auto) { return "fraction_transferred_when_ingested"; }, snapshot.intracellular.transfer);
    }
};

struct concentrations_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        if (!schema.concentrations) return;
        const auto& snapshot = schema.snapshot;
        for (const auto& column : snapshot.metabolism.columns)
            if (column.direction == BioFVM::metabolic_direction::consumption)
                scalar(visit, [&](const auto& fields) { return "intracellular_" + fields[column.substrate]; }, "mM",
                       [&](std::size_t slot) {
                           const double total = snapshot.cell(slot).phenotype.total;
                           const auto index = slot * schema.fields.size() + column.substrate;
                           return total > 0 ? snapshot.intracellular.amounts[index] / (total * 1e-3) : 0;
                       });
    }
};

struct energy_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        const auto readout = [&](const auto& data, std::size_t width, std::size_t column,
                                 const char* name, const char* units = "fmol/min") {
            if (data.enabled)
                scalar(visit, [name](auto) { return name; }, units, [&](std::size_t slot) {
                    return data.values.empty() ? 0 : data.values[slot * width + column];
                });
        };
        constexpr std::array atp {"atp_oxidative", "atp_glycolytic", "atp_total",
                                       "oxygen_atp_linked", "oxygen_leak", "oxygen_unassigned"};
        static_assert(std::size(atp) == BioFVM::resident_atp_columns);
        for (std::size_t i = 0; i < std::size(atp); ++i)
            readout(snapshot.atp_rates, std::size(atp), i, atp[i]);
        readout(snapshot.buffer, 1, 0, "extracellular_ph", "none");
        readout(snapshot.biosynthesis, BioFVM::resident_biosynthesis_columns, 0, "biomass_produced");
        readout(snapshot.biosynthesis, BioFVM::resident_biosynthesis_columns, 1, "biomass_maintenance_satisfied", "none");
        readout(snapshot.biosynthesis, BioFVM::resident_biosynthesis_columns, 2, "biomass_maintenance_shortfall");
    }
};
}
