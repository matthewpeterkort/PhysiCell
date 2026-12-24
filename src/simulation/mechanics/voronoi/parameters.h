#pragma once

#include "simulation/precision.h"

namespace BioFVM::voronoi
{
struct parameters
{
    real radius_um{};
    real preferred_height_um{};
    real area_modulus_pN_per_um3{};
    real perimeter_modulus_pN_per_um{};
    real preferred_shape_index{};
    real drag_pN_min_per_um{};
    real alignment_per_min{};
    real edge_propulsion_fraction{};
    real normal_drag_pN_min_per_um{};

    bool enabled() const { return radius_um > 0; }
};

struct vector
{
    real x{}, y{};
};

struct shape
{
    real area{}, perimeter{}, free_length{};
    unsigned int contacts{};
    vector exposed_normal_um{};
};

struct observation
{
    shape boundary;
    vector elastic_pN;
    vector propulsion_pN;
};
} // namespace BioFVM::voronoi
