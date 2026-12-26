#pragma once

#include "simulation/population_records.h"

namespace BioFVM
{
struct mechanics_membership_link
{
    cell_slot next, previous;
    int voxel;
};

struct spatial_xyz
{
    coordinate position[3];
};

// In a one-type population a neighbor contributes its radius and position.
// The owning cell checks eligibility before computing forces. Contact
// readback only visits rows with a positive count from that same pass.
struct single_type_radius
{
    real radius;
    static constexpr int type = 0;
};

struct resident_pair_cell
{
    real radius;
    resident_type_index type;
    bool evaluate, domain_wall;
};

struct type_pair_strength
{
    real repulsion, adhesion;
};
}
