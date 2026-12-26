#pragma once

#include "simulation/population/lifecycle/seeding/initial_measurement.h"

namespace BioFVM
{
// All four measurements are nonnegative. Resolve the complete row before
// applying attachment, then area and finally any explicit traction.
struct plate_seed
{
    real gap{-1}, attached{-1}, area{}, traction{-1};

    PC_HOST_DEVICE void assign(const initial_measurement& item)
    {
        switch (item.quantity)
        {
        case measured_quantity::plate_gap: gap = item.value; break;
        case measured_quantity::plate_attached: attached = item.value; break;
        case measured_quantity::plate_area: area = item.value; break;
        case measured_quantity::plate_traction: traction = item.value; break;
        default: break;
        }
    }
};
}
