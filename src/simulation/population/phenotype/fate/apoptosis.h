#pragma once

#include "simulation/intracellular/state/resident.h"
#include "simulation/intracellular/device/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/intracellular/population/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION bool advance_apoptosis(intrinsic_apoptosis& execution, const apoptosis_parameters& parameters,
                                               real* amounts, real volume, real dt, const chemistry_clock& clock)
{
    const bool before = execution.commitment_time < 0;
    if (!execution.advance(parameters, amounts, volume, dt, clock.time))
        return false;
    if (before && execution.pending())
        clock.lineage.record_timed(clock.id, lineage_event_kind::apoptosis_commitment, execution.commitment_time);
    return true;
}
}
