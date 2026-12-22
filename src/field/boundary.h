#pragma once

#include "simulation/precision.h"
#include "well_fluid.h"
#include <cstddef>

namespace BioFVM
{
struct Boundary_Change
{
    double step;
    std::size_t face_index;
    real value;
};

enum class Medium_Action : unsigned char { replace, evaporate, return_sample, transfer };

struct Medium_Change
{
    double step;
    unsigned int substrate;
    Medium_Action action;
    real fraction;
    real fresh;
};

// A field sum is in the native concentration units. Each voxel has the
// same capacity for this fixed-volume schedule.
struct Medium_Receipt
{
    std::size_t sequence;
    Medium_Change change;
    unsigned int voxels;
    double before_sum, after_sum;
    fluid_transfer liquid{};
    double withdrawn_fmol = -1;
};

enum class Field_Face : unsigned int { xmin, xmax, ymin, ymax, zmin, zmax };

struct Fixed_Field_Face
{
    unsigned int substrate;
    Field_Face face;
    real value;
};
}
