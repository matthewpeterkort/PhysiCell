#pragma once

#include "gpu/host_device.h"

#include <array>

namespace BioFVM
{
enum class spatial_dimension : unsigned char { plane_xy = 2, space_xyz = 3 };

constexpr spatial_dimension model_dimension(bool use_2d)
{
    return use_2d ? spatial_dimension::plane_xy : spatial_dimension::space_xyz;
}

PC_HOST_DEVICE
constexpr int active_axes(spatial_dimension dimension)
{
    return static_cast<int>(dimension);
}

PC_HOST_DEVICE
constexpr bool is_planar(spatial_dimension dimension)
{
    return dimension == spatial_dimension::plane_xy;
}
inline std::array<double, 3> model_cell_position(spatial_dimension dimension, std::array<double, 3> position)
{
    if (is_planar(dimension))
        position[2] = 0.0;
    return position;
}
} // namespace BioFVM
