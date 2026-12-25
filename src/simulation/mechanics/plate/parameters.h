#pragma once

#include "simulation/precision.h"

namespace BioFVM
{
struct coating_disk
{
    double center_x_um{}, center_y_um{}, radius_um{};
    real exterior_fraction{};
};

struct plate_surface
{
    real stiffness_kPa{}, ligand_sites_per_um2{};
    bool enabled{};
    coating_disk coating{};
};

enum class initial_traction_mode : unsigned char { specified, equilibrium };

struct spreading_parameters
{
    real initial_area{}, target_area{}, relaxation_min{}, minimum_height{}, maximum_height{};
    real cell_modulus_kPa{}, contractile_strain{}, ligand_half_per_um2{}, traction_min{}, initial_force{};
    initial_traction_mode initial_traction{initial_traction_mode::specified};
    real traction_pN_per_um2{};
    bool round_on_division{}, round_on_release{};
};

struct extrusion_parameters
{
    real initiation_per_min{}, pressure_half{}, hill{}, stroke_um{}, speed_um_per_min{};
};

struct plate_parameters
{
    real initial_gap_um{}, settling_um_per_min{}, attachment_per_min{}, detachment_per_min{};
    bool enabled{}, initially_attached{}, release_at_division{}, release_at_death{};
    spreading_parameters spreading{};
    bool vertical{};
    real vertical_mobility{};
    extrusion_parameters extrusion{};
};

struct plate_wash
{
    double step;
    real remove_suspended, remove_unbound, remove_attached;
};
}
