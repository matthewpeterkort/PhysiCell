#pragma once

#include "simulation/population/storage/chemistry/resident.h"
#include "simulation/cell/chemistry/allocation.h"
#include "simulation/population/lifecycle/lineage/events.h"
#include "simulation/population/phenotype/chemistry/clock.h"

namespace BioFVM
{
KOKKOS_INLINE_FUNCTION bool advance_spindle(mitotic_progression& spindle, const mitosis_parameters& p,
                                            reaction_inputs& inputs, const chemical_regulator* regulators,
                                            const chemistry_clock& clock, real dt)
{
    inputs.lacks_template = spindle.units == 0;
    inputs.unattached_units = real(spindle.unattached);
    inputs.chromosome_imbalance = spindle.imbalance(p);
    inputs.missegregated_units = real(spindle.errors);
    if (inputs.phase == p.phase)
    {
        const auto factor = [&](regulator_range r) { return inputs.modulation(regulators, r); };
        const auto interval = spindle_interval::integrate(p.attachment * factor(p.attachment_regulators),
            p.detachment, p.merotely * factor(p.merotely_regulators), p.correction * factor(p.correction_regulators), dt);
        if (!spindle.advance(interval, p.failure * factor(p.failure_regulators), clock.seed, clock.event, clock.id))
            return false;
    }
    return true;
}
}
