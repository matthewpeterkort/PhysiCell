#pragma once

#include "io/snapshot/observations/context.h"

#include <functional>

namespace PhysiCell
{
template<class Visit, class Name, class Read>
void scalar(Visit visit, Name name, std::string_view units, Read read, Sharing policy = Sharing::projected)
{
    visit(name, units, 1, policy, [&](const Snapshot_Row& row, std::size_t) { return read(row.record); });
}

// Bind the shared record once for a family of literal labels and member accessors.
template<class Visit, class Rows>
auto member_scalars(Visit visit, const Rows& rows)
{
    return [visit, &rows](const char* name, std::string_view units, auto member) {
        scalar(visit, [name](const auto&) { return name; }, units,
               [&](std::size_t slot) { return std::invoke(member, rows[slot]); });
    };
}

// A label pass invokes only name factories. The row pass invokes only
// accessors, including for projected rows and imported type defaults.
struct metabolic_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        const auto width = snapshot.metabolism.columns.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto& column = snapshot.metabolism.columns[i];
            scalar(visit, [&](const auto& fields) { return column.name(fields[column.substrate]); }, "fmol/min",
                  [&](std::size_t slot) {
                      return snapshot.metabolism.values.empty() ? 0 : snapshot.metabolism.values[slot * width + i];
                  });
        }
    }
};

struct chromatin_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        const auto width = snapshot.chromatin.names.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto observe = [&](const char* prefix, auto read) {
                scalar(visit, [&](const auto&) { return prefix + snapshot.chromatin.names[i]; }, "none",
                      [&](std::size_t slot) { return read(snapshot.chromatin.values[slot * width + i]); });
            };
            observe("chromatin_accessible_", [](const auto& state) { return state.accessible(); });
            observe("chromatin_reversible_", [](const auto& state) { return state.reversible; });
            observe("chromatin_persistent_", [](const auto& state) { return state.persistent; });
        }
    }
};

struct hypoxia_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& snapshot = schema.snapshot;
        if (snapshot.hypoxia.enabled)
            scalar(visit, [](const auto&) { return "hypoxia_memory"; }, "none",
                  [&](std::size_t slot) { return snapshot.hypoxia.values[slot]; });
    }
};

struct protein_observations
{
    template<class Visit> static void describe(const Snapshot_Schema& schema, Visit visit)
    {
        const auto& protein = schema.snapshot.protein_synthesis;
        if (protein.tracks.growth)
            scalar(visit, [](auto) { return "pending_protein_solid"; }, "um^3",
                   [&](std::size_t slot) { return protein.pending_solid[slot]; });
        if (protein.tracks.maintenance)
            scalar(visit, [](auto) { return "maintenance_shortfall_history"; }, "none",
                   [&](std::size_t slot) { return protein.maintenance_history[slot]; });
    }
};
}
