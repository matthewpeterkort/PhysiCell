#pragma once

#include "gpu/device_buffer.h"
#include "simulation/field/device.h"

namespace BioFVM
{
// A divergence-free graph of prescribed flows. All mobile fields see
// the same amount of liquid transported on each directed link.
class well_circulation
{
    device_buffer<liquid_region> regions;
    device_buffer<liquid_inlet> inlets;
    device_buffer<real> next;
    std::size_t voxels{};
    double largest_rate{}, dt{}, opening_ml{};

public:
    bool active() const { return regions.capacity() != 0; }
    void initialize(const gpu_solver_params& params);
    void transport(real* concentrations, const fluid_snapshot& fill);
};
}
