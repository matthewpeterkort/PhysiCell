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

enum class Medium_Action : unsigned char { replace, evaporate };

struct Medium_Change
{
    double step;
    unsigned int substrate;
    Medium_Action action;
    real fraction;
    real fresh;
};

enum class Field_Face : unsigned int { xmin, xmax, ymin, ymax, zmin, zmax };

struct Fixed_Field_Face
{
    unsigned int substrate;
    Field_Face face;
    real value;
};
}
