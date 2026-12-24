// Generated from the native configuration schemas. Run scripts/generate_config_fields.py to update.
#pragma once

#include <array>
#include <string_view>

namespace PhysiCell::model_fields
{
inline constexpr std::array<std::string_view, 23> settings{
    "domain",
    "overall",
    "options",
    "save",
    "microenvironment_setup",
    "initial_conditions",
    "cell_definitions",
    "user_parameters",
    "buffer_model",
    "matrix",
    "vascular_supply",
    "plate_surface",
    "finite_voronoi",
    "cell_rules",
    "cell_insertions",
    "medium_schedule",
    "boundary_schedule",
    "plate_washes",
    "well_fluid",
    "track_lineage",
    "track_medium",
    "custom_metadata",
    "settings",
};
inline constexpr std::array<std::string_view, 10> domain{
    "x_min",
    "x_max",
    "y_min",
    "y_max",
    "z_min",
    "z_max",
    "dx",
    "dy",
    "dz",
    "use_2D",
};
inline constexpr std::array<std::string_view, 6> overall{
    "max_time",
    "dt_diffusion",
    "dt_mechanics",
    "dt_phenotype",
    "time_units",
    "space_units",
};
inline constexpr std::array<std::string_view, 4> save{
    "folder",
    "full_data",
    "SVG",
    "legacy_data",
};
inline constexpr std::array<std::string_view, 4> fullData{
    "enable",
    "interval",
    "flux_columns",
    "lineage_columns",
};
inline constexpr std::array<std::string_view, 7> options{
    "legacy_random_points_on_sphere_in_divide",
    "disable_automated_spring_adhesions",
    "virtual_wall_at_domain_edge",
    "gpu_mechanics_bin_width",
    "gpu_spring_degree",
    "gpu_mechanics_work",
    "random_seed",
};
inline constexpr std::array<std::string_view, 2> microenvironment{
    "substrates",
    "options",
};
inline constexpr std::array<std::string_view, 4> fieldOptions{
    "calculate_gradients",
    "track_internalized_substrates_in_each_agent",
    "initial_condition",
    "dirichlet_nodes",
};
inline constexpr std::array<std::string_view, 7> substrate{
    "name",
    "units",
    "ID",
    "initial_condition",
    "physical_parameter_set",
    "Dirichlet_boundary_condition",
    "Dirichlet_options",
};
inline constexpr std::array<std::string_view, 2> physical{
    "diffusion_coefficient",
    "decay_rate",
};
inline constexpr std::array<std::string_view, 3> fixedBoundary{
    "ID",
    "enabled",
    "value",
};
inline constexpr std::array<std::string_view, 12> finiteVoronoi{
    "radius_um",
    "preferred_height_um",
    "area_modulus_pN_per_um3",
    "perimeter_modulus_pN_per_um",
    "preferred_shape_index",
    "drag_pN_min_per_um",
    "alignment_per_min",
    "edge_propulsion_fraction",
    "normal_drag_pN_min_per_um",
    "basal_fibers",
    "area_tension_pN_per_um",
    "anchorage",
};
inline constexpr std::array<std::string_view, 5> basalFibers{
    "half_area_um2",
    "area_hill",
    "basal_fraction",
    "polar_fraction",
    "aligned_fraction",
};
inline constexpr std::array<std::string_view, 4> sheetAnchorage{
    "half_area_um2",
    "area_hill",
    "crowded_drag_ratio",
    "edge_drag_ratio",
};
inline constexpr std::array<std::string_view, 13> IntracellularChemistry{
    "species",
    "reactions",
    "substeps",
    "replication",
    "dna_damage",
    "lesion_classes",
    "molecular_checkpoint",
    "intrinsic_apoptosis",
    "record_fluxes",
    "division_partition",
    "chromatin",
    "gene_expression",
    "mitosis",
};
inline constexpr std::array<std::string_view, 5> IntracellularSpecies{
    "name",
    "substrate",
    "initial_fmol",
    "inventory",
    "compartment",
};
inline constexpr std::array<std::string_view, 6> DivisionPartition{
    "name",
    "pools",
    "fraction",
    "shares",
    "mode",
    "orientation",
};
inline constexpr std::array<std::string_view, 9> GeneExpression{
    "transcript",
    "synthesis",
    "decay",
    "initial_molecules",
    "on_rate_per_min",
    "off_rate_per_min",
    "initial",
    "daughter",
    "daughter_fraction",
};
inline constexpr std::array<std::string_view, 16> IntracellularReaction{
    "name",
    "reactants",
    "products",
    "law",
    "rate",
    "driver",
    "half_mM",
    "inhibitor",
    "catalyst",
    "inhibition_half_mM",
    "area_um2",
    "external",
    "phase",
    "generation",
    "cycle_state",
    "regulators",
};
inline constexpr std::array<std::string_view, 15> ChromatinLocus{
    "name",
    "transcription",
    "initial_accessible",
    "initial_reversible",
    "initial_persistent",
    "write_per_min",
    "lock_per_min",
    "reopen_per_min",
    "erase_per_min",
    "accessible_output",
    "reversible_output",
    "persistent_output",
    "maintenance",
    "writer",
    "eraser",
};
inline constexpr std::array<std::string_view, 10> ProteinSynthesis{
    "reference_volume_um3",
    "capacity_fmol_residues_per_min",
    "amino_acid_pool",
    "energy_pool",
    "spent_energy_pool",
    "proteins",
    "size_basis",
    "capacity_regulators",
    "solid_growth",
    "expression_capacities",
};
inline constexpr std::array<std::string_view, 16> ProteinProduction{
    "name",
    "synthesis_fmol_per_min",
    "residues_per_protein",
    "energy_per_protein",
    "half_life_min",
    "recycling_fraction",
    "priority",
    "regulators",
    "phase",
    "generation",
    "turnover_regulators",
    "immature_pool",
    "maturation_per_min",
    "degradation_reactions",
    "translation_activity",
    "counting",
};
inline constexpr std::array<std::string_view, 4> TranslationActivity{
    "on_rate_per_min",
    "off_rate_per_min",
    "initial",
    "daughter",
};
inline constexpr std::array<std::string_view, 10> Metabolism{
    "uptake",
    "membrane",
    "glycolysis",
    "conversions",
    "atp",
    "biosynthesis",
    "oxidation",
    "carbon_entry",
    "share_voxel_response",
    "support_footprint",
};
}
