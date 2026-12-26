#pragma once

#include "simulation/intracellular/records/index.h"
#include "simulation/intracellular/records/regulation.h"

namespace BioFVM
{
struct mitosis_parameters
{
    unsigned int phase = no_chemical_index, link{}, g1{}, g1_link{}, reference_units{};
    unsigned int cyclin_column = no_chemical_index;
    real attachment{}, detachment{}, merotely{}, correction{}, nondisjunction{}, daughter_gain{}, failure{}, slip_below{};
    regulator_range attachment_regulators{}, merotely_regulators{}, correction_regulators{}, failure_regulators{};

    PC_HOST_DEVICE bool enabled() const { return reference_units != 0; }
};
}
