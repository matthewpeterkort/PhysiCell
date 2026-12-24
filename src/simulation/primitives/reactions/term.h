#pragma once

#include "gpu/host_device.h"
#include "simulation/precision.h"
#include "simulation/primitives/identity/indices.h"

namespace BioFVM::primitives
{
enum class chemical_rate : unsigned char { constant, first_order, saturation, mass_action, enzyme, permeation };

struct StoichiometricTerm
{
    SpeciesId species;
    real coefficient;
};
}
