#pragma once

#include "gpu/device_buffer.h"
#include "simulation/field/device.h"
#include "simulation/field/device/mesh/wet_column.h"

namespace BioFVM
{
class extracellular_chemistry
{
    device_buffer<bath_species> species;
    device_buffer<mobile_pair> binding;
    device_buffer<soluble_conversion> conversions;
    device_buffer<mobile_product> products;
    device_buffer<adsorption_site> adsorption;
    device_buffer<double> capacity, extent, scratch;
    device_buffer<surface_state> surface;
    std::size_t plane{}, count{}, batch{}, liquid_sites{};
    unsigned int substeps{};

public:
    void initialize(const gpu_solver_params& p);
    bool enabled() const { return substeps != 0; }
    void advance(real* values, well_section section, double volume_ml, double dt);
    void capture(extracellular_snapshot& out) const;

    template<class Stream, class Archive>
    void checkpoint(Stream& stream, Archive& archive)
    {
        if (!enabled()) return;
        archive.template expect<std::uint32_t>(0x45434d01, "extracellular chemistry format");
        stream.column(surface.data(), surface.capacity());
        stream.column(extent.data(), extent.capacity());
    }
};
}
