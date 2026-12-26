#pragma once

#include "gpu/device_buffer.h"
#include "simulation/field/device.h"
#include "simulation/field/records/mesh/wet_column.h"

#include <cmath>

namespace BioFVM
{
// The public field stays in native precision. Keep the part of the last
// reaction update that did not fit in it, in the same concentration units.
struct bath_concentration
{
    real* value;
    float* residual;

    KOKKOS_FUNCTION double load(std::size_t voxel) const
    {
        const double c = value[voxel];
        return residual && c > 0 ? fmax(0., c + residual[voxel]) : c;
    }

    KOKKOS_FUNCTION void store(std::size_t voxel, double c) const
    {
        value[voxel] = real(c);
        if (residual) residual[voxel] = float(c - double(value[voxel]));
    }
};

struct bath_roundoff
{
    float* data;
    const bath_species* species;
    std::size_t size, count;

    KOKKOS_FUNCTION bath_concentration row(real* values, std::size_t i) const
    {
        return {values + species[i].field * count, data ? data + i * count : nullptr};
    }

    // Only liquid transfers start from a field number instead of a reaction index.
    KOKKOS_FUNCTION bath_concentration field(real* values, std::size_t s) const
    {
        if (data)
            for (std::size_t i = 0; i < size; ++i)
                if (species[i].field == s) return row(values, i);
        return {values + s * count, nullptr};
    }
};

class extracellular_chemistry
{
    device_buffer<bath_species> species;
    device_buffer<mobile_pair> binding;
    device_buffer<soluble_conversion> conversions;
    device_buffer<mobile_product> products;
    device_buffer<adsorption_site> adsorption;
    device_buffer<double> capacity, extent, scratch;
    device_buffer<surface_state> surface;
    device_buffer<float> residual;
    std::size_t plane{}, count{}, batch{}, liquid_sites{};
    unsigned int substeps{};

public:
    void initialize(const gpu_solver_params& p);
    bool enabled() const { return substeps != 0; }
    bath_roundoff roundoff(const bath_species* host = nullptr) const
    {
        return {residual.data(), host ? host : species.data(), species.capacity(), count};
    }
    void advance(real* values, well_section section, double volume_ml, double dt);
    void capture(extracellular_snapshot& out) const;

    template<class Stream, class Archive>
    void checkpoint(Stream& stream, Archive& archive)
    {
        if (!enabled()) return;
        constexpr std::uint32_t original = 0x45434d01, compensated = 0x45434d02;
        const bool legacy = !residual.capacity() || (archive.loading() && archive.next_is(original));
        archive.template expect<std::uint32_t>(legacy ? original : compensated, "extracellular chemistry format");
        stream.column(surface.data(), surface.capacity());
        stream.column(extent.data(), extent.capacity());
        if (!legacy) stream.column(residual.data(), residual.capacity());
        else if (residual.capacity()) fill_bytes(residual.data(), 0, residual.capacity() * sizeof(float));
    }
};
}
