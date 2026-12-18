#pragma once

#include "simulation/precision.h"

namespace BioFVM
{
enum class Field_Face : unsigned int { xmin, xmax, ymin, ymax, zmin, zmax };

struct Fixed_Field_Face
{
    unsigned int substrate;
    Field_Face face;
    real value;
};
}
