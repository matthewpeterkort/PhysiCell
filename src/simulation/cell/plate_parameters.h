#pragma once

#include "simulation/precision.h"

namespace BioFVM
{
struct plate_surface
{
    real stiffness_kPa{}, ligand_sites_per_um2{};
    bool enabled{};
};

struct spreading_parameters
{
    real initial_area{}, target_area{}, relaxation_min{}, minimum_height{}, maximum_height{};
    real cell_modulus_kPa{}, contractile_strain{}, ligand_half_per_um2{}, traction_min{}, initial_force{};
    real traction_pN_per_um2{};
    bool round_on_division{}, round_on_release{};
};

struct plate_parameters
{
    real initial_gap_um{}, settling_um_per_min{}, attachment_per_min{}, detachment_per_min{};
    bool enabled{}, initially_attached{}, release_at_division{}, release_at_death{};
    spreading_parameters spreading{};
    bool vertical{};
    real vertical_mobility{};
};

struct plate_wash
{
    double step;
    real remove_suspended, remove_unbound, remove_attached;
};
}
