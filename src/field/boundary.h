#pragma once

#include "simulation/precision.h"
#include <cstddef>

namespace BioFVM
{
struct Boundary_Change
{
    double step;
    std::size_t face_index;
    real value;
};

enum class Field_Face : unsigned int { xmin, xmax, ymin, ymax, zmin, zmax };

struct Fixed_Field_Face
{
    unsigned int substrate;
    Field_Face face;
    real value;
};
}
