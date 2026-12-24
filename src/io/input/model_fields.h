// Generated from the native configuration schemas. Run scripts/generate_config_fields.py to update.
#pragma once

#include <array>
#include <string_view>

namespace PhysiCell::model_fields
{
inline constexpr std::array<std::string_view, 12> finiteVoronoi{
    "radius_um", "preferred_height_um", "area_modulus_pN_per_um3", "perimeter_modulus_pN_per_um",
    "preferred_shape_index", "drag_pN_min_per_um", "alignment_per_min", "edge_propulsion_fraction",
    "normal_drag_pN_min_per_um", "basal_fibers", "area_tension_pN_per_um", "anchorage"};
inline constexpr std::array<std::string_view, 4> sheetAnchorage{
    "half_area_um2", "area_hill", "crowded_drag_ratio", "edge_drag_ratio"};
inline constexpr std::array<std::string_view, 5> basalFibers{
    "half_area_um2", "area_hill", "basal_fraction", "polar_fraction", "aligned_fraction"};
inline constexpr std::array<std::string_view, 10> domain{
    "x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "dx", "dy", "dz", "use_2D"};
inline constexpr std::array<std::string_view, 6> overall{
    "max_time", "dt_diffusion", "dt_mechanics", "dt_phenotype", "time_units", "space_units"};
inline constexpr std::array<std::string_view, 7> options{
    "legacy_random_points_on_sphere_in_divide", "disable_automated_spring_adhesions",
    "virtual_wall_at_domain_edge", "gpu_mechanics_bin_width", "gpu_spring_degree", "gpu_mechanics_work",
    "random_seed"};
inline constexpr std::array<std::string_view, 4> save{
    "folder", "full_data", "SVG", "legacy_data"};
inline constexpr std::array<std::string_view, 4> fullData{
    "enable", "interval", "flux_columns", "lineage_columns"};
inline constexpr std::array<std::string_view, 2> microenvironment{
    "substrates", "options"};
inline constexpr std::array<std::string_view, 7> substrate{
    "name", "units", "ID", "initial_condition", "physical_parameter_set", "Dirichlet_boundary_condition",
    "Dirichlet_options"};
inline constexpr std::array<std::string_view, 2> physical{
    "diffusion_coefficient", "decay_rate"};
inline constexpr std::array<std::string_view, 3> fixedBoundary{
    "ID", "enabled", "value"};
inline constexpr std::array<std::string_view, 4> fieldOptions{
    "calculate_gradients", "track_internalized_substrates_in_each_agent", "initial_condition", "dirichlet_nodes"};
inline constexpr std::array<std::string_view, 4> externalInput{
    "type", "folder", "filename", "enabled"};
inline constexpr std::array<std::string_view, 1> initialConditions{
    "cell_positions"};
inline constexpr std::array<std::string_view, 6> cell{
    "name", "parent_type", "ID", "phenotype", "custom_data", "initial_parameter_distributions"};
inline constexpr std::array<std::string_view, 17> phenotype{
    "intracellular_chemistry", "metabolism", "protein_synthesis", "volume", "cycle", "death", "secretion",
    "motility", "mechanics", "cell_interactions", "cell_transformations", "cell_integrity", "plate_attachment",
    "spreading", "growth", "adaptation", "matrix_response"};
inline constexpr std::array<std::string_view, 9> cellVolume{
    "total", "nuclear", "fluid_fraction", "fluid_change_rate", "cytoplasmic_biomass_change_rate",
    "nuclear_biomass_change_rate", "calcified_fraction", "calcification_rate", "relative_rupture_volume"};
inline constexpr std::array<std::string_view, 7> cycle{
    "code", "initial_phase", "name", "phase_transition_rates", "phase_durations",
    "standard_asymmetric_division", "initial_elapsed"};
inline constexpr std::array<std::string_view, 23> settings{
    "domain", "overall", "options", "save", "microenvironment_setup", "initial_conditions", "cell_definitions",
    "user_parameters", "buffer_model", "matrix", "vascular_supply", "plate_surface", "finite_voronoi",
    "cell_rules", "cell_insertions", "medium_schedule", "boundary_schedule", "plate_washes", "well_fluid",
    "track_lineage", "track_medium", "custom_metadata", "settings"};
inline constexpr std::array<std::string_view, 2> parameter{
    "parameter", "units"};
inline constexpr std::array<std::string_view, 11> mechanics{
    "attachment_elastic_constant", "attachment_rate", "cell_BM_adhesion_strength", "cell_BM_repulsion_strength",
    "cell_cell_adhesion_strength", "cell_cell_repulsion_strength", "detachment_rate",
    "relative_maximum_adhesion_distance", "maximum_number_of_attachments", "cell_adhesion_affinities", "options"};
inline constexpr std::array<std::string_view, 3> chemotaxis{
    "direction", "substrate", "enabled"};
inline constexpr std::array<std::string_view, 3> advancedChemotaxis{
    "enabled", "normalize_each_gradient", "chemotactic_sensitivities"};
inline constexpr std::array<std::string_view, 4> motilityOptions{
    "enabled", "use_2D", "chemotaxis", "advanced_chemotaxis"};
inline constexpr std::array<std::string_view, 4> motility{
    "speed", "persistence_time", "migration_bias", "options"};
inline constexpr std::array<std::string_view, 5> mediumEvent{
    "time", "fraction", "concentration", "substrate", "action"};
inline constexpr std::array<std::string_view, 4> boundaryEvent{
    "time", "concentration", "substrate", "face"};
inline constexpr std::array<std::string_view, 4> insertion{
    "time", "positions", "cells", "defaults"};
inline constexpr std::array<std::string_view, 7> ruleset{
    "version", "protocol", "format", "folder", "filename", "csv_data", "enabled"};
inline constexpr std::array<std::string_view, 2> namedRate{
    "value", "name"};
inline constexpr std::array<std::string_view, 5> secretion{
    "secretion_rate", "secretion_target", "uptake_rate", "net_export_rate", "name"};
inline constexpr std::array<std::string_view, 9> cellInteractions{
    "dead_phagocytosis_rate", "apoptotic_phagocytosis_rate", "necrotic_phagocytosis_rate",
    "other_dead_phagocytosis_rate", "attack_damage_rate", "attack_duration", "live_phagocytosis_rates",
    "attack_rates", "fusion_rates"};
inline constexpr std::array<std::string_view, 4> phaseTransition{
    "value", "start_index", "end_index", "fixed_duration"};
inline constexpr std::array<std::string_view, 4> phaseDuration{
    "value", "index", "erlang_stages", "fixed_duration"};
inline constexpr std::array<std::string_view, 2> divisionProbabilities{
    "enabled", "probabilities"};
inline constexpr std::array<std::string_view, 6> deathParameters{
    "unlysed_fluid_change_rate", "lysed_fluid_change_rate", "cytoplasmic_biomass_change_rate",
    "nuclear_biomass_change_rate", "calcification_rate", "relative_rupture_volume"};
inline constexpr std::array<std::string_view, 7> death{
    "death_rate", "code", "name", "parameters", "phase_transition_rates", "transition_rates", "phase_durations"};
inline constexpr std::array<std::string_view, 10> distribution{
    "min", "max", "mu", "sigma", "lower_bound", "upper_bound", "behavior", "type", "enabled", "check_base"};
inline constexpr std::array<std::string_view, 13> IntracellularChemistry{
    "species", "reactions", "substeps", "replication", "dna_damage", "lesion_classes", "molecular_checkpoint",
    "intrinsic_apoptosis", "record_fluxes", "division_partition", "chromatin", "gene_expression", "mitosis"};
inline constexpr std::array<std::string_view, 5> IntracellularSpecies{
    "name", "substrate", "initial_fmol", "inventory", "compartment"};
inline constexpr std::array<std::string_view, 16> IntracellularReaction{
    "name", "reactants", "products", "law", "rate", "driver", "half_mM", "inhibitor", "catalyst",
    "inhibition_half_mM", "area_um2", "external", "phase", "generation", "cycle_state", "regulators"};
inline constexpr std::array<std::string_view, 6> ReactionRegulator{
    "source", "name", "effect", "half", "units", "hill"};
inline constexpr std::array<std::string_view, 16> Replication{
    "phase", "exit_phase", "nucleotide", "target_fmol", "rate_fmol_per_min", "forks", "analog", "analog_weight",
    "stress_per_fmol", "shortage_stress_per_fmol", "repair_per_min", "arrest_threshold", "recovery_threshold",
    "death_rate_per_stress", "initial_progress", "initial_stress"};
inline constexpr std::array<std::string_view, 36> ReplicationForks{
    "entry_phase", "licensed_origins", "template_bp", "nucleotides_per_bp", "speed_bp_per_min", "stall_per_min",
    "restart_per_min", "initial_fired_origins", "licensing_kinase", "early_kinase", "late_kinase",
    "phosphorylation_per_mM_min", "dephosphorylation_per_min", "initial_phosphorylated",
    "early_firing_per_mM_min", "late_firing_per_mM_min", "stall_per_analog", "collapse_per_min",
    "bp_per_collapse", "gap_fill_bp_per_min", "daughter_fraction", "origin_licensing", "firing_regulators",
    "max_concurrent_forks", "additional_nucleotides_per_bp", "restart_regulators", "collapse_regulators",
    "recovery", "dormant_origins", "label_at_min", "polymerase", "tolerance", "repriming", "remodeling",
    "cleavage", "termination"};
inline constexpr std::array<std::string_view, 5> OriginLicensing{
    "free_helicase", "loaded_helicase", "helicases_per_origin", "minimum_loaded_origins", "limit_loading"};
inline constexpr std::array<std::string_view, 6> ForkRecovery{
    "shortage_restart_per_min", "shortage_collapse_per_min", "analog_repair_per_min", "analog_collapse_per_min",
    "excised_analog", "repair_regulators"};
inline constexpr std::array<std::string_view, 4> DormantOrigins{
    "kinase", "sites_per_stalled_fork", "firing_per_mM_min", "regulators"};
inline constexpr std::array<std::string_view, 5> ForkPolymerase{
    "enzyme", "nucleotide_km_mM", "analog_km_mM", "nucleotide_kcat_per_min", "analog_kcat_per_min"};
inline constexpr std::array<std::string_view, 9> ForkTolerance{
    "polymerase", "bound_polymerase", "recruitment_per_mM_min", "release_per_min", "tract_bp",
    "speed_bp_per_min", "regulators", "extension_regulators", "handoff_per_mM_min"};
inline constexpr std::array<std::string_view, 7> ForkRepriming{
    "primase", "fill_enzyme", "recruitment_per_mM_min", "gap_bp", "fill_bp_per_min", "exit_policy", "regulators"};
inline constexpr std::array<std::string_view, 20> ForkRemodeling{
    "remodeler", "restorer", "protector", "bound_protector", "nuclease", "energy_pool", "spent_energy_pool",
    "reversal_per_mM_min", "restore_per_mM_min", "binding_per_mM_min", "release_per_min", "collapse_per_min",
    "degradation_bp_per_min", "accessible_bp", "atp_per_reversal", "atp_per_restoration",
    "nuclease_turnover_per_min", "obstruction", "products", "regulators"};
inline constexpr std::array<std::string_view, 4> ForkCleavage{
    "nuclease", "rate_per_mM_min", "turnover_per_min", "regulators"};
inline constexpr std::array<std::string_view, 2> ForkTermination{
    "extension_nt", "extension_per_min"};
inline constexpr std::array<std::string_view, 11> DNADamage{
    "lesion_class", "lesions_per_collapse", "initial_lesions", "lesions_per_min", "repair_per_min",
    "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol", "daughter_fraction",
    "induction_regulators", "repair_regulators"};
inline constexpr std::array<std::string_view, 13> LesionClass{
    "lesion_class", "lesions_per_collapse", "initial_lesions", "lesions_per_min", "repair_per_min",
    "synthesis_lesions_per_fmol", "analog_lesions_per_fmol", "shortage_lesions_per_fmol", "daughter_fraction",
    "induction_regulators", "repair_regulators", "lesions_per_cleavage", "repair_routes"};
inline constexpr std::array<std::string_view, 9> LesionRepair{
    "name", "enzyme", "rate_per_min", "turnover_per_min", "phase", "energy_pool", "spent_energy_pool",
    "energy_per_lesion", "regulators"};
inline constexpr std::array<std::string_view, 7> MolecularCheckpoint{
    "phase", "next_phase", "activity", "pause_mM", "resume_mM", "commit_mM", "mode"};
inline constexpr std::array<std::string_view, 22> IntrinsicApoptosis{
    "pore", "mitochondrial_c", "cytosolic_c", "apaf", "loaded_apaf", "pro9", "active9", "pro3", "active3",
    "mitochondrial_fraction", "cytosolic_fraction", "conductance_um3_per_pore_min", "assembly_per_mM_min",
    "activation9_per_mM_min", "activation3_per_mM_min", "apaf_subunits", "cleavage_target",
    "cleavage_per_mM_min", "mode", "target_sites", "pore_counting", "caspase9_timer"};
inline constexpr std::array<std::string_view, 2> Caspase9Timer{
    "released9", "release_per_min"};
inline constexpr std::array<std::string_view, 6> DivisionPartition{
    "name", "pools", "fraction", "shares", "mode", "orientation"};
inline constexpr std::array<std::string_view, 15> ChromatinLocus{
    "name", "transcription", "initial_accessible", "initial_reversible", "initial_persistent", "write_per_min",
    "lock_per_min", "reopen_per_min", "erase_per_min", "accessible_output", "reversible_output",
    "persistent_output", "maintenance", "writer", "eraser"};
inline constexpr std::array<std::string_view, 9> GeneExpression{
    "transcript", "synthesis", "decay", "initial_molecules", "on_rate_per_min", "off_rate_per_min", "initial",
    "daughter", "daughter_fraction"};
inline constexpr std::array<std::string_view, 14> Mitosis{
    "phase", "reference_units", "attachment_per_min", "detachment_per_min", "merotelic_probability",
    "correction_per_min", "nondisjunction_probability", "daughter_gain_probability",
    "cytokinesis_failure_probability", "attachment_regulators", "merotely_regulators", "correction_regulators",
    "failure_regulators", "slippage"};
inline constexpr std::array<std::string_view, 2> MitoticSlippage{
    "cyclin", "below_mM"};
inline constexpr std::array<std::string_view, 10> ProteinSynthesis{
    "reference_volume_um3", "capacity_fmol_residues_per_min", "amino_acid_pool", "energy_pool",
    "spent_energy_pool", "proteins", "size_basis", "capacity_regulators", "solid_growth",
    "expression_capacities"};
inline constexpr std::array<std::string_view, 16> ProteinProduction{
    "name", "synthesis_fmol_per_min", "residues_per_protein", "energy_per_protein", "half_life_min",
    "recycling_fraction", "priority", "regulators", "phase", "generation", "turnover_regulators",
    "immature_pool", "maturation_per_min", "degradation_reactions", "translation_activity", "counting"};
inline constexpr std::array<std::string_view, 4> TranslationActivity{
    "on_rate_per_min", "off_rate_per_min", "initial", "daughter"};
inline constexpr std::array<std::string_view, 1> CountedProtein{
    "initial_molecules"};
inline constexpr std::array<std::string_view, 3> SolidGrowth{
    "proteins", "solid_um3_per_fmol_residue", "nuclear_fraction"};
inline constexpr std::array<std::string_view, 4> ExpressionCapacity{
    "name", "targets", "log_sigma", "rho"};
inline constexpr std::array<std::string_view, 10> Metabolism{
    "uptake", "membrane", "glycolysis", "conversions", "atp", "biosynthesis", "oxidation", "carbon_entry",
    "share_voxel_response", "support_footprint"};
inline constexpr std::array<std::string_view, 4> MichaelisMenten{
    "substrate", "max_rate", "half_saturation", "hypoxic_uptake_factor"};
inline constexpr std::array<std::string_view, 9> MembraneExchange{
    "substrate", "kin", "kout", "initial_concentration", "lysis_release_fraction",
    "ingestion_transfer_fraction", "transport_only", "carrier", "carriers"};
inline constexpr std::array<std::string_view, 4> ReversibleCarrier{
    "capacity_fmol_per_min", "half_mM", "competitor", "competitor_half_mM"};
inline constexpr std::array<std::string_view, 6> Glycolysis{
    "glucose", "lactate", "lactate_per_glucose", "hypoxic_lactate_per_glucose", "acid", "acid_per_lactate"};
inline constexpr std::array<std::string_view, 4> Conversion{
    "substrate", "product", "yield_per_uptake", "hypoxic_yield_per_uptake"};
inline constexpr std::array<std::string_view, 8> ATPAccounting{
    "oxygen", "lactate", "p_to_o2", "leak_weight", "atp_linked_fraction", "leak_fraction",
    "glycolytic_atp_per_lactate", "coupling"};
inline constexpr std::array<std::string_view, 7> ATPCoupling{
    "energy_pool", "spent_energy_pool", "maintenance_fmol_per_min", "reference_volume_um3",
    "max_recharges_per_carrier_per_min", "size_basis", "maintenance_memory_min"};
inline constexpr std::array<std::string_view, 4> Biosynthesis{
    "stoichiometry", "maintenance", "requested_biomass_rate", "volume_per_biomass_fmol"};
inline constexpr std::array<std::string_view, 2> BiomassStoichiometry{
    "substrate", "coefficient"};
inline constexpr std::array<std::string_view, 2> MaintenanceDemand{
    "substrate", "rate"};
inline constexpr std::array<std::string_view, 5> Oxidation{
    "substrate", "oxygen", "product", "oxygen_per_substrate", "product_per_substrate"};
inline constexpr std::array<std::string_view, 2> CarbonEntry{
    "species", "reactions"};
inline constexpr std::array<std::string_view, 2> CarbonSpecies{
    "substrate", "carbon_atoms"};
inline constexpr std::array<std::string_view, 4> CarbonReaction{
    "name", "inputs", "outputs", "requested_rate"};
inline constexpr std::array<std::string_view, 2> CarbonTerm{
    "substrate", "coefficient"};
inline constexpr std::array<std::string_view, 3> GrowthControl{
    "nutrient", "crowding", "biomass"};
inline constexpr std::array<std::string_view, 4> MinimumSupply{
    "substrate", "half_response", "source", "power"};
inline constexpr std::array<std::string_view, 2> PressureInhibition{
    "half_response", "power"};
inline constexpr std::array<std::string_view, 2> MinimumBiomass{
    "half_response", "power"};
inline constexpr std::array<std::string_view, 5> HypoxiaResponse{
    "oxygen", "threshold", "induction_time", "recovery_time", "initial"};
inline constexpr std::array<std::string_view, 1> ContactGuidance{
    "strength"};
inline constexpr std::array<std::string_view, 8> CellSpreading{
    "initial_area_um2", "target_area_um2", "relaxation_min", "minimum_height_um", "maximum_height_um",
    "division", "detachment", "traction"};
inline constexpr std::array<std::string_view, 5> BasalTraction{
    "cell_modulus_kPa", "contractile_strain", "ligand_half_per_um2", "relaxation_min", "initial_pN"};
inline constexpr std::array<std::string_view, 9> PlateAttachment{
    "initial_gap_um", "initially_attached", "settling_um_per_min", "attachment_per_min", "detachment_per_min",
    "division", "death", "vertical_mobility", "extrusion"};
inline constexpr std::array<std::string_view, 5> LiveExtrusion{
    "initiation_per_min", "pressure_half", "hill", "stroke_um", "speed_um_per_min"};
inline constexpr std::array<std::string_view, 7> WellFluid{
    "initial_ml", "events", "layers", "surface_gases", "circulation", "geometry", "chemistry"};
inline constexpr std::array<std::string_view, 10> LiquidEvent{
    "time", "withdraw_ml", "evaporate_ml", "add_ml", "fresh_mM", "return_sample", "duration_min",
    "withdrawal_mask", "addition_mask", "evaporation_mask"};
inline constexpr std::array<std::string_view, 3> SurfaceGas{
    "substrate", "equilibrium_mM", "velocity_um_per_min"};
inline constexpr std::array<std::string_view, 3> LiquidFlow{
    "from_voxel", "to_voxel", "flux_um3_per_min"};
inline constexpr std::array<std::string_view, 4> WellGeometry{
    "shape", "center_um", "radius_um", "depths_um"};
inline constexpr std::array<std::string_view, 5> ExtracellularChemistry{
    "substeps", "inventories", "binding", "adsorption", "conversions"};
inline constexpr std::array<std::string_view, 6> MobileBinding{
    "name", "solute", "partner", "complex", "association_per_mM_min", "dissociation_per_min"};
inline constexpr std::array<std::string_view, 9> SurfaceBinding{
    "name", "solute", "initial_occupancy", "association_per_mM_min", "dissociation_per_min", "loss_per_min",
    "capacity_fmol", "capacity_fmol_per_um2", "site_weights"};
inline constexpr std::array<std::string_view, 4> ExtracellularConversion{
    "name", "reactant", "products", "rate_per_min"};
inline constexpr std::array<std::string_view, 5> BufferModel{
    "acid_field", "initial_ph", "water_p_kw", "components", "share_voxel_response"};
inline constexpr std::array<std::string_view, 5> BufferComponent{
    "name", "pka", "kind", "total_mM", "co2_mM"};
inline constexpr std::array<std::string_view, 1> FiberMatrix{
    "geometry"};
inline constexpr std::array<std::string_view, 2> PerfusedVessels{
    "geometry", "exchange"};
inline constexpr std::array<std::string_view, 3> VesselExchange{
    "substrate", "blood_concentration", "permeability"};
inline constexpr std::array<std::string_view, 4> CoatingDisk{
    "center_x_um", "center_y_um", "radius_um", "exterior_fraction"};
inline constexpr std::array<std::string_view, 3> PlateSurface{
    "stiffness_kPa", "ligand_sites_per_um2", "coating_disk"};
inline constexpr std::array<std::string_view, 4> PlateWash{
    "time", "remove_suspended", "remove_unbound", "remove_attached"};
}
