#pragma once

#include "simulation/population/snapshot.h"

namespace PhysiCell
{
enum class observation_group { metabolism, expression, adaptation, count };

// A label pass invokes only name factories. The row pass invokes only
// accessors, including for projected rows and imported type defaults.
struct metabolic_observations
{
    static constexpr auto group = observation_group::metabolism;

    template<class Visit> static void describe(const BioFVM::resident_snapshot& snapshot, Visit visit)
    {
        const auto width = snapshot.metabolic_columns.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto& column = snapshot.metabolic_columns[i];
            visit([&](const auto& fields) { return column.name(fields[column.substrate]); }, "fmol/min",
                  [&](std::size_t slot) {
                      return snapshot.metabolic_rates.empty() ? 0 : snapshot.metabolic_rates[slot * width + i];
                  });
        }
    }
};

struct chromatin_observations
{
    static constexpr auto group = observation_group::expression;

    template<class Visit> static void describe(const BioFVM::resident_snapshot& snapshot, Visit visit)
    {
        const auto width = snapshot.locus_names.size();
        for (std::size_t i = 0; i < width; ++i)
        {
            const auto observe = [&](const char* prefix, auto read) {
                visit([&](const auto&) { return prefix + snapshot.locus_names[i]; }, "none",
                      [&](std::size_t slot) { return read(snapshot.chromatin[slot * width + i]); });
            };
            observe("chromatin_accessible_", [](const auto& state) { return state.accessible(); });
            observe("chromatin_reversible_", [](const auto& state) { return state.reversible; });
            observe("chromatin_persistent_", [](const auto& state) { return state.persistent; });
        }
    }
};

struct hypoxia_observations
{
    static constexpr auto group = observation_group::adaptation;

    template<class Visit> static void describe(const BioFVM::resident_snapshot& snapshot, Visit visit)
    {
        if (snapshot.tracks_hypoxia)
            visit([](const auto&) { return "hypoxia_memory"; }, "none",
                  [&](std::size_t slot) { return snapshot.hypoxia_memory[slot]; });
    }
};

// Insert each family once. The two passes and the sentinel tests use the
// same ordered subset at each legacy insertion point.
template<class... Families> struct observation_plan
{
    const BioFVM::resident_snapshot& snapshot;
    static_assert(((Families::group < observation_group::count) && ...));

    template<observation_group Group, class Apply> static void each(Apply apply)
    {
        const auto select = [&]<class Family> {
            if constexpr (Family::group == Group) apply.template operator()<Family>();
        };
        (select.template operator()<Families>(), ...);
    }

    template<observation_group Group, class Visit> void visit(Visit visitor) const
    {
        each<Group>([&]<class Family> { Family::describe(snapshot, visitor); });
    }
};

using Snapshot_Observations = observation_plan<metabolic_observations, chromatin_observations, hypoxia_observations>;
}
