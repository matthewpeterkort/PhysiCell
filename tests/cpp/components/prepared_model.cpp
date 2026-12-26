// Test-only semantic records. Keep these member lists independent of the authoring schema.
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/intracellular/model/network.h"
#include "simulation/field/host/microenvironment.h"
#include "simulation/run/run_settings.h"
#include "simulation/model/initial_tissue.h"
#include "simulation/population/setup_data.h"
#include "simulation/run/run.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <ranges>

namespace PhysiCell
{
namespace
{
struct Capture
{
    std::ofstream output;

    template<class... T>
    void fields(const T&... values)
    {
        ((write(values), output << ' '), ...);
    }

    template<class... T>
    void section(std::string_view name, const T&... values)
    {
        output << name << '\t';
        fields(values...);
        output << '\n';
    }

    template<class T>
    void write(const T& value)
    {
        if constexpr (std::is_arithmetic_v<T>)
            output << +value;
        else if constexpr (std::is_enum_v<T>)
            output << +static_cast<std::underlying_type_t<T>>(value);
        else if constexpr (std::is_same_v<T, std::string>)
            output << value.size() << ':' << value;
        else if constexpr (std::ranges::range<T>)
        {
            output << '[';
            for (const auto& item : value)
                fields(item);
            output << ']';
        }
        else if constexpr (requires { value.first; value.second; })
            fields(value.first, value.second);
        else if constexpr (requires { *value; })
        {
            output << (value ? '+' : '-');
            if (value) write(*value);
        }
        else
            record(value);
    }

    void record(const BioFVM::fixed_coordinate& v) { fields(v.ticks()); }

    void record(const Custom_Cell_Data& v)
    {
        fields(v.scalar_count(), v.vector_count());
        for (std::size_t i = 0; i < v.scalar_count(); ++i)
            fields(v.scalar_metadata(i), v[i]);
        for (std::size_t i = 0; i < v.vector_count(); ++i)
            fields(v.vector_metadata(i), v.vector_value(i));
    }

    void record(const BioFVM::response_curve& v)
    {
        fields(v.half, v.power);
    }
    void record(const BioFVM::growth_control& v)
    {
        fields(v.nutrient, v.crowding, v.biomass, v.source, v.input, v.entry_rate);
    }
    void record(const BioFVM::hypoxia_response& v)
    {
        fields(v.threshold, v.induction_time, v.recovery_time, v.initial, v.substrate);
    }
    void record(const BioFVM::coating_disk& v)
    {
        fields(v.center_x_um, v.center_y_um, v.radius_um, v.exterior_fraction);
    }
    void record(const BioFVM::plate_surface& v)
    {
        fields(v.stiffness_kPa, v.ligand_sites_per_um2, v.enabled, v.coating);
    }
    void record(const BioFVM::spreading_parameters& v)
    {
        fields(v.initial_area, v.target_area, v.relaxation_min, v.minimum_height, v.maximum_height,
               v.cell_modulus_kPa, v.contractile_strain, v.ligand_half_per_um2, v.traction_min, v.initial_force,
               v.initial_traction, v.traction_pN_per_um2, v.round_on_division, v.round_on_release);
    }
    void record(const BioFVM::extrusion_parameters& v)
    {
        fields(v.initiation_per_min, v.pressure_half, v.hill, v.stroke_um, v.speed_um_per_min);
    }
    void record(const BioFVM::plate_parameters& v)
    {
        fields(v.initial_gap_um, v.settling_um_per_min, v.attachment_per_min, v.detachment_per_min, v.enabled,
               v.initially_attached, v.release_at_division, v.release_at_death, v.spreading, v.vertical,
               v.vertical_mobility, v.extrusion);
    }
    void record(const BioFVM::plate_wash& v)
    {
        fields(v.step, v.remove_suspended, v.remove_unbound, v.remove_attached);
    }
    void record(const BioFVM::Cartesian_Mesh& v)
    {
        fields(v.bounding_box, v.x_coordinates, v.y_coordinates, v.z_coordinates, v.dx, v.dy, v.dz, v.dV,
               v.uniform_mesh, v.regular_mesh, v.units);
    }
    void record(const BioFVM::bath_species& v)
    {
        fields(v.field, v.units_per_mM);
    }
    void record(const BioFVM::mobile_pair& v)
    {
        fields(v.solute, v.partner, v.complex, v.association, v.dissociation);
    }
    void record(const BioFVM::adsorption_site& v)
    {
        fields(v.solute, v.association, v.dissociation, v.loss);
    }
    void record(const BioFVM::mobile_product& v)
    {
        fields(v.species, v.coefficient);
    }
    void record(const BioFVM::soluble_conversion& v)
    {
        fields(v.reactant, v.first, v.end, v.rate);
    }
    void record(const BioFVM::surface_state& v)
    {
        fields(v.bound, v.lost);
    }
    void record(const BioFVM::extracellular_program& v)
    {
        fields(v.substeps, v.species, v.binding, v.conversions, v.products, v.adsorption, v.capacity,
               v.initial_fraction, v.sites, v.channels);
    }
    void record(const BioFVM::floor_grid& v)
    {
        fields(v.xmin, v.ymin, v.dx, v.dy, v.center_x, v.center_y, v.radius, v.nx, v.ny, v.wet_columns);
    }
    void record(const BioFVM::liquid_event& v)
    {
        fields(v.step, v.withdraw_ml, v.evaporate_ml, v.add_ml, v.return_sample, v.incoming, v.ports);
    }
    void record(const BioFVM::surface_gas& v)
    {
        fields(v.substrate, v.equilibrium, v.velocity_um_per_min);
    }
    void record(const BioFVM::delivery_ports& v)
    {
        fields(v.withdrawal, v.addition, v.evaporation);
    }
    void record(const BioFVM::liquid_inlet& v)
    {
        fields(v.source, v.fraction);
    }
    void record(const BioFVM::liquid_region& v)
    {
        fields(v.target, v.first, v.end, v.turnover_per_min);
    }
    void record(const BioFVM::fluid_program& v)
    {
        fields(v.area_um2, v.initial_ml, v.events, v.field_units_per_mM, v.layers, v.gases, v.chemistry,
               v.ports, v.regions, v.inlets, v.column_fraction, v.floor, v.grid_depth_um);
    }
    void record(const BioFVM::Boundary_Change& v)
    {
        fields(v.step, v.face_index, v.value);
    }
    void record(const BioFVM::Medium_Change& v)
    {
        fields(v.step, v.substrate, v.action, v.fraction, v.fresh);
    }
    void record(const BioFVM::Fixed_Field_Face& v)
    {
        fields(v.substrate, v.face, v.value);
    }
    void record(const BioFVM::vessel_exchange& v)
    {
        fields(v.index, v.blood, v.fraction);
    }
    void record(const BioFVM::fiber_direction& v)
    {
        fields(v.axis, v.alignment);
    }
    void record(const BioFVM::Initial_Field_File& v)
    {
        fields(v.format);
    }
    void record(const BioFVM::Buffer_Component& v)
    {
        fields(v.pka, v.total_mM, v.co2_mM);
    }
    void record(const BioFVM::Buffer_Model& v)
    {
        fields(v.active, v.share_voxel_response, v.acid_substrate, v.initial_ph, v.water_p_kw, v.components);
    }
    void record(const BioFVM::Microenvironment_Options& v)
    {
        fields(v.name, v.time_units, v.spatial_units, v.dx, v.dy, v.dz, v.X_range, v.Y_range, v.Z_range,
               v.initial_condition_vector, v.initial_field_file, v.simulate_2D, v.fixed_faces,
               v.boundary_schedule, v.medium_schedule, v.fluid, v.buffer, v.fibers, v.vessels,
               v.track_internalized_substrates_in_each_agent);
    }
    void record(const BioFVM::Microenvironment& v)
    {
        fields(v.options, v.mesh, v.spatial_units, v.time_units, v.name, v.density_names, v.density_units,
               v.diffusion_coefficients, v.decay_rates, v.initial_concentrations());
    }
    void record(const BioFVM::voronoi::fiber_parameters& v)
    {
        fields(v.half_area_um2, v.area_hill, v.basal_fraction, v.polar_fraction, v.aligned_fraction);
    }
    void record(const BioFVM::voronoi::anchorage_parameters& v)
    {
        fields(v.half_area_um2, v.area_hill, v.crowded_drag_ratio, v.edge_drag_ratio);
    }
    void record(const BioFVM::voronoi::parameters& v)
    {
        fields(v.radius_um, v.preferred_height_um, v.area_modulus_pN_per_um3, v.perimeter_modulus_pN_per_um,
               v.preferred_shape_index, v.drag_pN_min_per_um, v.alignment_per_min, v.edge_propulsion_fraction,
               v.normal_drag_pN_min_per_um, v.basal_fibers, v.area_tension_pN_per_um, v.anchorage);
    }
    void record(const BioFVM::gpu_cell_location& v)
    {
        fields(v.position, v.mechanics_voxel, v.diffusion_voxel);
    }
    void record(const BioFVM::gpu_phenotype_input& v)
    {
        fields(v.total, v.nuclear, v.fluid, v.nuclear_solid, v.cytoplasmic_solid, v.calcified, v.target_fluid,
               v.target_nuclear, v.target_ratio, v.fluid_rate, v.nuclear_rate, v.cytoplasmic_rate,
               v.calcification_rate, v.damage, v.damage_rate, v.repair_rate);
    }
    void record(const BioFVM::resident_substrate& v)
    {
        fields(v.uptake, v.saturation, v.export_rate, v.secretion);
    }
    void record(const BioFVM::scheduled_cell& v)
    {
        fields(v.position, v.type, v.total_volume);
    }
    void record(const BioFVM::adhesion_parameters& v)
    {
        fields(v.affinity_profile, v.attachment_limit);
    }
    void record(const BioFVM::volume_capture& v)
    {
        fields(v.radius, v.rupture_volume, v.cytoplasmic_target, v.geometry_type, v.nuclei);
    }
    void record(const BioFVM::kinematics_capture& v)
    {
        fields(v.previous_velocity, v.motility, v.speed, v.bias_direction, v.orientation, v.pressure);
    }
    void record(const BioFVM::resident_cell& v)
    {
        fields(v.id, v.phase, v.type, v.death, v.active, v.movable, v.outside, v.divide, v.remove,
               v.attack_stop_pending, v.volume, v.phenotype, v.kinematics, v.elapsed, v.death_rates,
               v.substrate_profile, v.adhesion);
    }
    void record(const BioFVM::resident_direction& v)
    {
        fields(v.axes);
    }
    void record(const BioFVM::resident_imports& v)
    {
        fields(v.types, v.orientations);
    }
    void record(const BioFVM::initial_measurement& v)
    {
        fields(v.row, v.quantity, v.index, v.value);
    }
    void record(const PhysiCell::Variable_Metadata& v)
    {
        fields(v.name, v.units, v.conserved_quantity);
    }
    void record(const PhysiCell::Phase& v)
    {
        fields(v.index, v.code, v.name, v.division_at_phase_exit, v.removal_at_phase_exit, v.entry);
    }
    void record(const PhysiCell::Phase_Link& v)
    {
        fields(v.start_phase_index, v.end_phase_index, v.fixed_duration, v.arrest_until_rupture,
               v.erlang_stages);
    }
    void record(const PhysiCell::Cycle_Data& v)
    {
        fields(v.current_phase_index, v.elapsed_time_in_phase, v.prepared_rates());
    }
    void record(const PhysiCell::Cycle_Model& v)
    {
        fields(v.name, v.time_units, v.code, v.phases, v.phase_links, v.default_phase_index, v.data);
    }
    void record(const PhysiCell::Asymmetric_Division& v)
    {
        fields(v.asymmetric_division_probabilities);
    }
    void record(const PhysiCell::Cycle& v)
    {
        fields(v.data, v.asymmetric_division);
    }
    void record(const PhysiCell::Death_Parameters& v)
    {
        fields(v.time_units, v.unlysed_fluid_change_rate, v.lysed_fluid_change_rate,
               v.cytoplasmic_biomass_change_rate, v.nuclear_biomass_change_rate, v.calcification_rate,
               v.relative_rupture_volume);
    }
    void record(const PhysiCell::Volume_Rates& v)
    {
        fields(v.cytoplasmic_biomass_change_rate, v.nuclear_biomass_change_rate, v.fluid_change_rate,
               v.calcification_rate);
    }
    void record(const PhysiCell::Death& v)
    {
        fields(v.rates, v.dead, v.current_death_model_index);
        for (std::size_t i = 0; i < v.rates.size(); ++i)
            fields(v.model(i), v.parameters(i));
    }
    void record(const PhysiCell::Volume& v)
    {
        fields(v.total, v.fluid, v.fluid_fraction, v.nuclear, v.nuclear_fluid, v.nuclear_solid, v.cytoplasmic,
               v.cytoplasmic_fluid, v.cytoplasmic_solid, v.calcified_fraction, v.rupture_volume,
               v.target_solid_cytoplasmic, v.target_solid_nuclear, v.target_fluid_fraction,
               v.target_cytoplasmic_to_nuclear_ratio, v.rates());
    }
    void record(const PhysiCell::Geometry& v)
    {
        fields(v.radius, v.nuclear_radius, v.surface_area, v.polarity);
    }
    void record(const PhysiCell::Mechanics& v)
    {
        fields(v.cell_cell_adhesion_strength, v.cell_BM_adhesion_strength, v.cell_cell_repulsion_strength,
               v.cell_BM_repulsion_strength, v.cell_adhesion_affinities, v.relative_maximum_adhesion_distance,
               v.maximum_number_of_attachments, v.attachment_elastic_constant, v.attachment_rate,
               v.detachment_rate);
    }
    void record(const PhysiCell::Motility& v)
    {
        fields(v.is_motile, v.persistence_time, v.migration_speed, v.migration_bias_direction, v.migration_bias,
               v.restrict_to_2D, v.motility_vector, v.chemotaxis_index, v.chemotaxis_direction,
               v.chemotactic_sensitivities);
    }
    void record(const PhysiCell::Secretion& v)
    {
        fields(v.secretion_rates, v.uptake_rates, v.saturation_densities, v.net_export_rates);
    }
    void record(const PhysiCell::Cell_Interactions& v)
    {
        fields(v.apoptotic_phagocytosis_rate, v.necrotic_phagocytosis_rate, v.other_dead_phagocytosis_rate,
               v.live_phagocytosis_rates, v.attack_rates, v.immunogenicities, v.attack_damage_rate,
               v.total_damage_delivered, v.attack_duration, v.fusion_rates);
    }
    void record(const PhysiCell::Cell_Transformations& v)
    {
        fields(v.transformation_rates);
    }
    void record(const PhysiCell::Cell_Integrity& v)
    {
        fields(v.damage, v.damage_rate, v.damage_repair_rate);
    }
    void record(const PhysiCell::Michaelis_Menten& v)
    {
        fields(v.max_rate, v.half_saturation, v.hypoxic_uptake_factor);
    }
    void record(const PhysiCell::Membrane_Carrier& v)
    {
        fields(v.capacity, v.half, v.competitor_half, v.competitor);
    }
    void record(const PhysiCell::Membrane_Exchange& v)
    {
        fields(v.substrate, v.kin, v.kout, v.initial_concentration, v.lysis_release_fraction,
               v.ingestion_transfer_fraction, v.transport_only, v.carrier, v.carriers);
    }
    void record(const PhysiCell::Glycolysis& v)
    {
        fields(v.glucose, v.lactate, v.lactate_per_glucose, v.hypoxic_lactate_per_glucose, v.has_acid, v.acid,
               v.acid_per_lactate);
    }
    void record(const PhysiCell::Conversion& v)
    {
        fields(v.substrate, v.product, v.yield_per_uptake, v.hypoxic_yield_per_uptake);
    }
    void record(const PhysiCell::ATP_Coupling_Config& v)
    {
        fields(v.energy_pool, v.spent_energy_pool, v.size_basis, v.maintenance_fmol_per_min,
               v.reference_volume_um3, v.max_recharges_per_carrier_per_min, v.maintenance_memory_min);
    }
    void record(const PhysiCell::ATP_Accounting& v)
    {
        fields(v.oxygen, v.lactate, v.p_to_o2, v.leak_weight, v.atp_linked_fraction, v.leak_fraction,
               v.glycolytic_atp_per_lactate, v.coupling);
    }
    void record(const PhysiCell::Substrate_Coefficient& v)
    {
        fields(v.substrate, v.coefficient);
    }
    void record(const PhysiCell::Maintenance_Demand& v)
    {
        fields(v.substrate, v.rate);
    }
    void record(const PhysiCell::Biosynthesis& v)
    {
        fields(v.stoichiometry, v.maintenance, v.requested_biomass_rate, v.volume_per_biomass_fmol);
    }
    void record(const PhysiCell::Oxidation& v)
    {
        fields(v.substrate, v.oxygen, v.product, v.oxygen_per_substrate, v.product_per_substrate);
    }
    void record(const PhysiCell::Carbon_Entry_Species& v)
    {
        fields(v.substrate, v.carbon_atoms);
    }
    void record(const PhysiCell::Carbon_Entry_Reaction& v)
    {
        fields(v.name, v.inputs, v.outputs, v.requested_rate);
    }
    void record(const PhysiCell::Carbon_Entry& v)
    {
        fields(v.species, v.reactions);
    }
    void record(const PhysiCell::Metabolism& v)
    {
        fields(v.uptake, v.membrane, v.glycolysis, v.conversions, v.atp, v.biosynthesis, v.oxidation,
               v.carbon_entry, v.share_voxel_response, v.support_footprint);
    }
    void record(const PhysiCell::Phenotype& v)
    {
        fields(v.cycle, v.death, v.volume, v.geometry, v.mechanics, v.motility, v.secretion, v.metabolism,
               v.intracellular_chemistry, v.protein_synthesis, v.growth, v.hypoxia, v.plate, v.matrix_guidance,
               v.cell_integrity, v.cell_interactions, v.cell_transformations);
    }
    void record(const PhysiCell::Signal_Descriptor& v)
    {
        fields(v.kind, v.target);
    }
    void record(const PhysiCell::Rule_Signal& v)
    {
        fields(v.name, v.source, v.half_max, v.hill_power, v.increases, v.applies_to_dead);
    }
    void record(const PhysiCell::Hypothesis_Rule& v)
    {
        fields(v.behavior, v.behavior_index, v.base_value, v.min_value, v.max_value, v.signals);
    }
    void record(const PhysiCell::Cell_Behavior& v)
    {
        fields(v.motility_bias, v.asymmetric_division, v.virtual_wall);
    }
    void record(const PhysiCell::Cell_Definition& v)
    {
        fields(v.type, v.name, v.is_movable, v.custom_data, v.behavior, v.cycle_model,
               v.relative_rupture_volume, v.phenotype, v.rules);
    }
    void record(const PhysiCell::Intracellular_Species& v)
    {
        fields(v.name, v.substrate, v.initial_amount, v.inventory, v.compartment);
    }
    void record(const PhysiCell::Reaction_Regulator& v)
    {
        fields(v.source, v.name, v.units, v.half, v.hill, v.activates);
    }
    void record(const PhysiCell::Intracellular_Reaction& v)
    {
        fields(v.name, v.law, v.driver, v.inhibitor, v.catalyst, v.reactants, v.products, v.rate, v.half,
               v.inhibition_half, v.area_um2, v.external, v.phase, v.generation, v.quiescent, v.regulators);
    }
    void record(const PhysiCell::Lesion_Repair_Config& v)
    {
        fields(v.name, v.enzyme, v.energy_pool, v.spent_energy_pool, v.rate, v.turnover, v.cost, v.phase,
               v.regulators);
    }
    void record(const PhysiCell::DNA_Damage_Config& v)
    {
        fields(v.initial, v.induction, v.repair, v.daughter_fraction, v.synthesis_yield, v.analog_yield,
               v.shortage_yield, v.induction_regulators, v.repair_regulators, v.lesion_class, v.collapse_yield,
               v.cleavage_yield, v.routes);
    }
    void record(const PhysiCell::Origin_Licensing_Config& v)
    {
        fields(v.free_helicase, v.loaded_helicase, v.helicases_per_origin, v.minimum_loaded_origins,
               v.limit_loading);
    }
    void record(const PhysiCell::Fork_Recovery_Config& v)
    {
        fields(v.excised_analog, v.shortage_restart, v.shortage_collapse, v.analog_repair, v.analog_collapse,
               v.repair_regulators);
    }
    void record(const PhysiCell::Dormant_Origin_Config& v)
    {
        fields(v.kinase, v.sites_per_stalled_fork, v.firing_per_mM_min, v.regulators);
    }
    void record(const PhysiCell::Fork_Polymerase_Config& v)
    {
        fields(v.enzyme, v.nucleotide_km_mM, v.analog_km_mM, v.nucleotide_kcat_per_min, v.analog_kcat_per_min);
    }
    void record(const PhysiCell::Fork_Tolerance_Config& v)
    {
        fields(v.polymerase, v.bound_polymerase, v.recruitment_per_mM_min, v.release_per_min, v.tract_bp,
               v.speed_bp_per_min, v.regulators, v.extension_regulators, v.handoff_per_mM_min);
    }
    void record(const PhysiCell::Fork_Repriming_Config& v)
    {
        fields(v.primase, v.fill_enzyme, v.recruitment_per_mM_min, v.gap_bp, v.fill_bp_per_min, v.exit_policy,
               v.regulators);
    }
    void record(const PhysiCell::Fork_Termination_Config& v)
    {
        fields(v.extension_nt, v.extension_per_min);
    }
    void record(const PhysiCell::Fork_Cleavage_Config& v)
    {
        fields(v.nuclease, v.rate, v.turnover, v.regulators);
    }
    void record(const PhysiCell::Fork_Remodeling_Config& v)
    {
        fields(v.remodeler, v.restorer, v.protector, v.bound_protector, v.nuclease, v.energy_pool,
               v.spent_energy_pool, v.reversal_per_mM_min, v.restore_per_mM_min, v.binding_per_mM_min,
               v.release_per_min, v.collapse_per_min, v.degradation_bp_per_min, v.accessible_bp,
               v.atp_per_reversal, v.atp_per_restoration, v.nuclease_turnover_per_min, v.obstruction,
               v.products, v.regulators);
    }
    void record(const PhysiCell::Replication_Forks_Config& v)
    {
        fields(v.entry_phase, v.licensed_origins, v.initial_fired, v.licensing_kinase, v.early_kinase,
               v.late_kinase, v.template_bp, v.nucleotides_per_bp, v.speed, v.phosphorylate, v.dephosphorylate,
               v.initial_phosphorylated, v.early_rate, v.late_rate, v.stall, v.stall_per_analog, v.restart,
               v.collapse, v.bp_per_collapse, v.fill_speed, v.daughter_fraction, v.origin_licensing,
               v.firing_regulators, v.max_concurrent_forks, v.additional_nucleotides_per_bp,
               v.restart_regulators, v.collapse_regulators, v.recovery, v.dormant_origins, v.label_at_min,
               v.tolerance, v.repriming, v.remodeling, v.cleavage, v.termination, v.polymerase);
    }
    void record(const PhysiCell::Replication_Config& v)
    {
        fields(v.phase, v.exit_phase, v.nucleotide, v.analog, v.target, v.rate, v.analog_weight,
               v.stress_per_fmol, v.shortage_stress_per_fmol, v.repair_rate, v.arrest_threshold,
               v.recovery_threshold, v.death_rate_per_stress, v.initial_progress, v.initial_stress, v.forks);
    }
    void record(const PhysiCell::Molecular_Checkpoint_Config& v)
    {
        fields(v.phase, v.next_phase, v.activity, v.pause, v.resume, v.commit, v.molecular);
    }
    void record(const PhysiCell::Caspase9_Timer_Config& v)
    {
        fields(v.released9, v.release_per_min);
    }
    void record(const PhysiCell::Intrinsic_Apoptosis_Config& v)
    {
        fields(v.pore, v.mitochondrial_c, v.cytosolic_c, v.apaf, v.loaded_apaf, v.pro9, v.active9, v.pro3,
               v.active3, v.mitochondrial_fraction, v.cytosolic_fraction, v.conductance, v.assembly,
               v.activate9, v.activate3, v.subunits, v.substrate, v.sites, v.cleavage, v.irreversible,
               v.pore_counting, v.caspase9_timer);
    }
    void record(const PhysiCell::Mitotic_Progression_Config& v)
    {
        fields(v.phase, v.reference_units, v.attachment_per_min, v.detachment_per_min, v.merotelic_probability,
               v.correction_per_min, v.nondisjunction_probability, v.daughter_gain_probability,
               v.cytokinesis_failure_probability, v.attachment_regulators, v.merotely_regulators,
               v.correction_regulators, v.failure_regulators, v.cyclin, v.slip_below_mM);
    }
    void record(const PhysiCell::Protein_Production_Config& v)
    {
        fields(v.name, v.synthesis_fmol_per_min, v.residues_per_protein, v.energy_per_protein, v.priority,
               v.regulators, v.turnover_regulators, v.phase, v.generation, v.half_life_min,
               v.recycling_fraction, v.immature_pool, v.maturation_per_min, v.degradation_reactions,
               v.initial_molecules, v.translation_activity);
    }
    void record(const PhysiCell::Protein_Production_Config::Translation_Activity& v)
    {
        fields(v.on_rate_per_min, v.off_rate_per_min, v.initial, v.daughter);
    }
    void record(const PhysiCell::Expression_Capacity_Config& v)
    {
        fields(v.name, v.targets, v.log_sigma, v.rho);
    }
    void record(const PhysiCell::Solid_Growth_Config& v)
    {
        fields(v.proteins, v.solid_um3_per_fmol_residue, v.nuclear_fraction);
    }
    void record(const PhysiCell::Protein_Synthesis_Config& v)
    {
        fields(v.size_basis, v.reference_volume_um3, v.capacity_fmol_residues_per_min, v.amino_acid_pool,
               v.energy_pool, v.spent_energy_pool, v.capacity_regulators, v.proteins, v.expression_capacities,
               v.solid_growth);
    }
    void record(const PhysiCell::Division_Partition_Config& v)
    {
        fields(v.name, v.pools, v.mode, v.fraction, v.shares, v.share_count);
    }
    void record(const PhysiCell::Chromatin_Locus& v)
    {
        fields(v.name, v.transcription, v.initial_accessible, v.initial_reversible, v.initial_persistent,
               v.write_per_min, v.lock_per_min, v.reopen_per_min, v.erase_per_min, v.accessible_output,
               v.reversible_output, v.persistent_output, v.maintenance, v.writer, v.eraser);
    }
    void record(const PhysiCell::Gene_Expression_Config& v)
    {
        fields(v.transcript, v.synthesis, v.decay, v.initial, v.daughter, v.initial_molecules,
               v.on_rate_per_min, v.off_rate_per_min, v.daughter_fraction);
    }
    void record(const PhysiCell::Intracellular_Chemistry& v)
    {
        fields(v.gene_expression, v.division_partition, v.species, v.chromatin, v.reactions, v.replication,
               v.mitosis, v.dna_damage, v.lesion_classes, v.molecular_checkpoint, v.apoptosis, v.substeps,
               v.record_fluxes);
    }
    void record(const PhysiCell::Time_Steps& v)
    {
        fields(v.diffusion, v.mechanics, v.phenotype);
    }
    void record(const PhysiCell::PhysiCell_Settings& v)
    {
        fields(v.max_time, v.time_steps, v.time_units, v.space_units, v.full_save_interval, v.track_lineage,
               v.track_medium, v.dynamic_fill, v.spatial_fill, v.surface, v.sheet, v.plate_washes,
               v.enable_full_saves, v.flux_columns, v.disable_automated_spring_adhesions,
               v.gpu_mechanics_bin_width, v.gpu_spring_degree, v.cells_per_type);
    }
    void record(const PhysiCell::Initial_Distribution& v)
    {
        fields(v.cell_type, v.behavior, v.kind, v.check_base, v.min, v.max, v.mu, v.sigma, v.lower, v.upper);
    }
};
Capture capture;
}

void capture_model(const PhysiCell_Settings& settings, const BioFVM::Microenvironment& field,
                   const Cell_Definitions& definitions, const Initial_Tissue& tissue,
                   unsigned int seed)
{
    capture.section("run", settings, seed, tissue.cells_per_type, tissue.distributions);
    capture.section("environment", field);
    std::size_t rules = 0, signals = 0;
    for (const auto& cell : definitions.ordered)
    {
        rules += cell->rules.size();
        for (const auto& rule : cell->rules) signals += rule.signals.size();
    }
    capture.section("counts", field.density_names.size(), rules, signals);
    for (const auto& cell : definitions.ordered)
        capture.section("definition", *cell);
}

void capture_batch(double step, const std::vector<BioFVM::scheduled_cell>& cells,
                   const std::vector<BioFVM::initial_measurement>& measurements)
{
    capture.section("insertion", step, cells.size(), cells, measurements);
}

void capture_population(const BioFVM::Population_Setup& v)
{
    capture.section("population", v.generated_per_type, v.locations.size(), v.locations, v.imports, v.cells,
                    v.measurements, v.custom_data.defaults, v.custom_data.conserved, v.custom_values, v.initial_rates);
    capture.section("profiles", v.seed_types, v.insertion_types, v.substrate_indices, v.substrates, v.chemotaxis,
                    v.affinities, v.transformations, v.asymmetric_probabilities);
}
}

int main(int argc, char** argv) try
{
    if (argc != 4)
        throw std::invalid_argument("usage: capture yaml|binary input output");
    auto& output = PhysiCell::capture.output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(argv[3]);
    output << std::hexfloat;
    if (std::string_view(argv[1]) == "binary")
    {
        std::ifstream input(argv[2], std::ios::binary);
        std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>{input}, {});
        PhysiCell::validate_model(bytes);
    }
    else
        PhysiCell::validate_model(argv[2]);
    output.close();
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
