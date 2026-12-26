#pragma once

#include "simulation/contracts/binding.h"
#include "simulation/field/records/mesh/fiber.h"
#include "simulation/field/device/mesh/well_mesh.h"
#include "simulation/mechanics/plate/coating.h"

namespace BioFVM
{
struct resident_plate_environment
{
    const plate_parameters* types{};
    coating_disk coating{};
    well_boundary well{};
    const fiber_direction* fibers{};
    real axial_depth{};

    PC_HOST_DEVICE bool enabled() const { return types || well.grid || fibers; }

    PC_HOST_DEVICE plate_parameters local(unsigned type, const position_frame& frame,
                                           const coordinate* position, real radius) const
    {
        return coating.radius_um > 0 ? local_plate(types[type], coated_fraction(coating, frame, position, radius))
                                    : types[type];
    }
};

struct environment_program
{
    const std::vector<plate_parameters>& types;
    coating_disk coating;
    well_boundary well;
    const fiber_direction* fibers;

    bool enabled() const { return !types.empty() || well.grid || fibers; }
};

struct environment_storage
{
    device_buffer<plate_parameters> types;
};

struct environment_binding
{
    using program_type = environment_program;
    using storage_type = environment_storage;
    using view_type = resident_plate_environment;
    static_assert(DeviceRecord<plate_parameters>);

    static view_type bind(const program_type& program, storage_type& storage)
    {
        return {program.types.empty() ? nullptr : storage.types.upload(program.types),
                program.coating, program.well, program.fibers};
    }
};
}
