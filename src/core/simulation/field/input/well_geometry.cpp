#include "well_geometry.h"
#include "physicell_api/well_generated.h"
#include "io/input/yaml_config.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace PhysiCell
{
void configure_well_geometry(Config_Node geometry, BioFVM::Microenvironment& field, double initial_ml)
{
    const auto& mesh = field.mesh;
    auto& p = field.options.fluid;
    const auto nx = mesh.x_coordinates.size();
    const auto ny = mesh.y_coordinates.size();
    const auto& box = mesh.bounding_box;
    const double plane = nx * ny * mesh.dx * mesh.dy;
    p.area_um2 = plane;
    const auto depth = mesh.dz * p.layers;
    double capacity = plane * depth;
    if (geometry)
    {
        const std::string_view kind = geometry.require("shape").as_string();
        if (kind != "disk" && kind != "measured") throw std::invalid_argument("Unknown well geometry shape");
        geometry.check_keys(physicell_api::WellGeometry::Traits::field_names, "well geometry");
        if (kind == "disk" && geometry.get("depths_um"))
            throw std::invalid_argument("Disk geometry cannot specify measured depths_um");
        if (kind == "measured" && (geometry.get("center_um") || geometry.get("radius_um")))
            throw std::invalid_argument("Measured geometry cannot specify disk center_um or radius_um");
        if (std::abs(box[3] - box[0] - nx * mesh.dx) > mesh.dx * 1e-8 ||
            std::abs(box[4] - box[1] - ny * mesh.dy) > mesh.dy * 1e-8)
            throw std::invalid_argument("Well geometry needs whole lateral voxels");
        p.floor.nx = nx;
        p.floor.ny = ny;
        p.floor.xmin = box[0];
        p.floor.ymin = box[1];
        p.floor.dx = mesh.dx;
        p.floor.dy = mesh.dy;
        p.column_fraction.resize(nx * ny);
        if (kind == "disk")
        {
            const auto center = geometry.require("center_um").items();
            if (center.size() != 2) throw std::invalid_argument("Disk center_um requires x and y");
            p.floor.center_x = center[0].as_double();
            p.floor.center_y = center[1].as_double();
            p.floor.radius = geometry.require("radius_um").as_double();
            if (!(p.floor.radius > 0) || p.floor.center_x - p.floor.radius < box[0] || p.floor.center_y - p.floor.radius < box[1] ||
                p.floor.center_x + p.floor.radius > box[3] || p.floor.center_y + p.floor.radius > box[4])
                throw std::invalid_argument("Disk must fit inside the well grid");
            p.area_um2 = std::numbers::pi * p.floor.radius * p.floor.radius;
            capacity = p.area_um2 * depth;
            for (std::size_t j = 0; j < ny; ++j)
                for (std::size_t i = 0; i < nx; ++i)
                    if (p.floor.in_disk(mesh.x_coordinates[i], mesh.y_coordinates[j]))
                        p.column_fraction[j * nx + i] = 1;
        }
        else
        {
            const auto values = geometry.require("depths_um").items();
            if (values.size() != nx * ny) throw std::invalid_argument("One depth required per lateral voxel");
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                const auto h = values[i].as_double();
                if (h < 0) throw std::invalid_argument("Well depths must be nonnegative");
                p.column_fraction[i] = h;
            }
        }
        const auto total = std::accumulate(p.column_fraction.begin(), p.column_fraction.end(), 0.0);
        if (!(total > 0) || !std::isfinite(total))
            throw std::invalid_argument("Well geometry must have positive finite capacity");
        for (auto& value : p.column_fraction)
            if (value > 0)
            {
                ++p.floor.wet_columns;
                value /= total;
            }
        if (kind == "measured")
        {
            p.area_um2 = mesh.dx * mesh.dy * p.floor.wet_columns;
            capacity = mesh.dx * mesh.dy * total;
        }
        p.grid_depth_um = depth;
        for (unsigned int voxel = 0; voxel < field.number_of_voxels(); ++voxel)
        {
            const auto fraction = p.column_fraction[voxel % p.column_fraction.size()];
            if (fraction > 0)
            {
                const auto volume = capacity * fraction / p.layers;
                if (!std::isnormal(BioFVM::real(volume)) || !std::isnormal(BioFVM::real(volume / mesh.dV)))
                    throw std::invalid_argument("Local volume exceeds selected precision");
                continue;
            }
            for (unsigned int s = 0; s < field.number_of_densities(); ++s)
                field.set_initial_density(voxel, s, 0);
        }
    }
    if (!(initial_ml > 0) || !std::isfinite(capacity) || std::abs(capacity / 1e12 - initial_ml) > initial_ml * 1e-8)
        throw std::invalid_argument("well_fluid initial_ml disagrees with grid capacity");
    p.initial_ml = initial_ml;
}
}
