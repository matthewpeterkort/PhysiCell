#pragma once

#include "io/snapshot/observations/cycle.h"

#include "io/snapshot/observations/chemistry.h"
#include "io/snapshot/observations/geometry.h"
#include "io/snapshot/observations/mechanics.h"
#include "io/snapshot/observations/plate.h"
#include "io/snapshot/observations/scalars.h"
#include "io/snapshot/observations/exchange.h"
#include "io/snapshot/observations/vectors.h"
#include "io/snapshot/observations/forks.h"

namespace PhysiCell
{
template<class... Families> struct observation_plan
{
    const Snapshot_Schema& schema;

    template<class Visit> void visit(Visit visitor) const
    {
        (Families::describe(schema, visitor), ...);
    }

    template<class Apply> static void each(Apply apply)
    {
        (apply.template operator()<Families>(), ...);
    }
};

using Snapshot_Observations = observation_plan<
    identity_observations,
    position_observations,
    total_observations,
    cycle_observations,
    components_observations,
    orientation_observations,
    motion_observations,
    nuclei_observations,
    contact_observations,
    death_observations,
    geometry_observations,
    mechanics_observations,
    motility_observations,
    exchange_observations,
    interactions_observations,
    metabolic_observations,
    concentrations_observations,
    chemical_observations,
    chromatin_observations,
    production_observations,
    genome_observations,
    fork_observations,
    lifetime_observations,
    protein_observations,
    energy_observations,
    hypoxia_observations,
    plate_observations,
    sheet_observations,
    custom_observations>;
}
