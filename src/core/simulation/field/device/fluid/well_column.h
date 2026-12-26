#pragma once

#include "gpu/device_buffer.h"
#include "simulation/field/device.h"
#include "simulation/field/records/mesh/wet_column.h"

namespace BioFVM
{
// The ordinary XY sweeps already account for decay. Only diffusion and
// transport across the free surface are added along the liquid depth.
struct layer_weight
{
    double incoming, inverse;
};

class well_column
{
    std::vector<double> diffusivity, units;
    std::vector<surface_gas> gases;
    unsigned int plane{}, layers{}, wet{};
    double dt{}, previous_depth{};
    device_buffer<double> exchanged;
    device_buffer<layer_weight> weights;

    void update_sweep(double depth);
public:
    bool active() const { return layers != 0; }
    void diffuse(gpu_field& field) const;

    void initialize(const gpu_solver_params& params);
    void advance_surface(real* concentrations, const fluid_snapshot& fill, well_section section);
    std::vector<double> net_fmol() const;
    bool layered() const { return layers > 1; }

    template<class Stream, class Archive>
    void checkpoint(Stream& stream, Archive& archive)
    {
        if (gases.empty()) return;
        archive.template expect<std::uint32_t>(0x47415301, "surface gas transfer format");
        stream.column(exchanged.data(), gases.size() * plane);
    }
};
}
