#pragma once

#include "simulation/precision.h"

#include <vector>

namespace BioFVM
{
struct resident_buffer_component
{
    real pka, total, co2;
};

struct resident_buffer_parameters
{
    bool active = false;
    bool share_voxel_response = false;
    unsigned int acid_substrate = 0, component_count = 0;
    real initial_ph = 0, water_p_kw = 0;
    bool shared_response() const { return active && share_voxel_response; }
    std::vector<resident_buffer_component> components;
};
}
