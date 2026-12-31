#pragma once

#include "simulation/precision.h"

namespace BioFVM::voronoi
{
struct fiber_shape_guidance
{
    real half_area_um2{}, area_hill{}, edge_weight{};
};

struct traction_site_parameters
{
    unsigned int isotropic_pairs{};
    real reach_fraction{};
};

struct fiber_parameters
{
    real half_area_um2{}, area_hill{}, basal_fraction{}, polar_fraction{}, aligned_fraction{};
    real edge_band_um{}, edge_force_limit_pN_per_um{};
    fiber_shape_guidance shape_guidance{};
    traction_site_parameters traction_sites{};
};

struct anchorage_parameters
{
    real half_area_um2{}, area_hill{}, crowded_drag_ratio{}, edge_drag_ratio{};
};

struct crowding_tension_parameters
{
    real half_area_um2{}, area_hill{}, maximum_pN_per_um{};
};

struct neighbor_alignment_parameters
{
    real radius_um{}, rate_per_min{};
};

struct free_edge_tension_parameters
{
    real tension_pN{}, junction_force_limit_pN{};
};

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
    fiber_parameters basal_fibers{};
    real area_tension_pN_per_um{};
    anchorage_parameters anchorage{};
    crowding_tension_parameters crowding_tension{};
    neighbor_alignment_parameters neighbor_alignment{};
    real edge_alignment_per_min{};
    real velocity_alignment_per_min{};
    real nuclear_repulsion_pN{};
    free_edge_tension_parameters free_edge_tension{};
    bool regulated_cortex{}, regulated_area_tension{};
    bool reads_shape{}, reads_local_area{};

    bool enabled() const { return radius_um > 0; }
    bool prepares_drive() const { return basal_fibers.half_area_um2 > 0 || anchorage.half_area_um2 > 0; }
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

struct fiber_forces
{
    real recruitment{}, edge_load_pN{};
    vector crawl_pN{};
    real aligned_pN{}, isotropic_pN{};
};

struct active_tension
{
    real line_pN{}, area_pN_per_um{};
};

struct observation
{
    shape boundary;
    vector elastic_pN;
    vector propulsion_pN;
    fiber_forces fibers{};
    real local_area_um2{}, drag_pN_min_per_um{};
    vector substrate_reaction_pN{};
    vector fiber_axis{};
};
} // namespace BioFVM::voronoi
