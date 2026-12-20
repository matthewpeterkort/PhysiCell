#pragma once

#include "boundary.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace BioFVM
{
class Cartesian_Mesh;

struct vessel_exchange
{
    std::size_t index;
    real blood, fraction;
};

struct Vessel_Segment
{
    std::array<double, 3> start, end;
    double radius;
};

struct Vessel_Permeability
{
    unsigned int substrate;
    real blood;
    double permeability;
};

struct Vascular_Supply
{
    std::vector<Vessel_Segment> segments;
    std::vector<Vessel_Permeability> permeabilities;
};

std::vector<vessel_exchange> prepare_vessel_exchange(const Cartesian_Mesh& mesh,
    std::span<const Fixed_Field_Face> fixed_faces, const Vascular_Supply& supply, double dt);
}
