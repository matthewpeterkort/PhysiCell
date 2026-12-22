#pragma once

#include "simulation/precision.h"

namespace BioFVM
{
struct plate_parameters
{
    real initial_gap_um{}, settling_um_per_min{}, attachment_per_min{}, detachment_per_min{};
    bool enabled{}, initially_attached{}, release_at_division{}, release_at_death{};
};

struct plate_wash
{
    double step;
    real remove_suspended, remove_unbound, remove_attached;
};
}
