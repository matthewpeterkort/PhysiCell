#pragma once

#include "io/snapshot/observations/chemistry.h"
#include "io/snapshot/observations/exchange.h"
#include "io/snapshot/observations/vectors.h"
#include "io/snapshot/observations/forks.h"

namespace PhysiCell
{
enum class observation_group { orientation, exchange, metabolism, concentrations, chemicals, expression, genome, forks, lifetime, protein, energy, adaptation, custom, count };

template<observation_group Group, class Family> struct registration
{
    static constexpr auto group = Group;
    using family = Family;
};

// Insert each family once. The two passes and the sentinel tests use the
// same ordered subset at each legacy insertion point.
template<class... Families> struct observation_plan
{
    const Snapshot_Schema& schema;
    static_assert(((Families::group < observation_group::count) && ...));

    template<observation_group Group, class Apply> static void each(Apply apply)
    {
        const auto select = [&]<class Family> {
            if constexpr (Family::group == Group) apply.template operator()<typename Family::family>();
        };
        (select.template operator()<Families>(), ...);
    }

    template<observation_group Group, class Visit> void visit(Visit visitor) const
    {
        each<Group>([&]<class Family> { Family::describe(schema, visitor); });
    }
};

using Snapshot_Observations = observation_plan<
    registration<observation_group::orientation, orientation_observations>,
    registration<observation_group::exchange, exchange_observations>,
    registration<observation_group::metabolism, metabolic_observations>,
    registration<observation_group::concentrations, concentrations_observations>,
    registration<observation_group::chemicals, chemical_observations>,
    registration<observation_group::expression, chromatin_observations>,
    registration<observation_group::genome, production_observations>,
    registration<observation_group::genome, genome_observations>,
    registration<observation_group::forks, fork_observations>,
    registration<observation_group::lifetime, lifetime_observations>,
    registration<observation_group::protein, protein_observations>,
    registration<observation_group::energy, energy_observations>,
    registration<observation_group::adaptation, hypoxia_observations>,
    registration<observation_group::custom, custom_observations>>;
}
