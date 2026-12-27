#include "simulation/cell/rules/setup/pack.h"
#include "simulation/population/setup/initial_rates.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/cell/model/signal_behavior.h"
#include "simulation/population/setup_data.h"

#include <algorithm>
#include <stdexcept>

namespace PhysiCell
{
using namespace BioFVM;

static gpu_rule pack_rule(const Hypothesis_Rule& rule, std::size_t type_count, resident_rule_program& program,
                          const metabolic_program& metabolism, voronoi::parameters& sheet)
{
    const auto first = static_cast<unsigned int>(program.signals.size());
    auto& contacts = program.contacts;
    const auto bind_contact = [&](unsigned int& column) {
        if (column == no_rule_column)
            column = contacts.width++;
        return column;
    };
    for (const auto& input : rule.signals)
    {
        gpu_rule_signal packed{real(1), real(input.half_max), real(input.hill_power),
                               0, input.increases, input.applies_to_dead};
        switch (input.source.kind)
        {
        case Signal_Kind::substrate: packed.index = input.source.target; break;
        case Signal_Kind::pressure: packed.source = gpu_rule_input::pressure; break;
        case Signal_Kind::internalized: packed.source = gpu_rule_input::internalized; packed.index = input.source.target; break;
        case Signal_Kind::metabolic_uptake:
        case Signal_Kind::metabolic_consumption:
        case Signal_Kind::metabolic_release:
        {
            const auto direction = input.source.kind == Signal_Kind::metabolic_uptake
                ? metabolic_direction::uptake : input.source.kind == Signal_Kind::metabolic_consumption
                ? metabolic_direction::consumption : metabolic_direction::release;
            packed.source = gpu_rule_input::metabolic_flux;
            packed.index = metabolism.column_index(direction, input.source.target);
            break;
        }
        case Signal_Kind::intracellular_concentration:
            packed.source = gpu_rule_input::intracellular;
            packed.index = input.source.target;
            break;
        case Signal_Kind::extracellular_ph: packed.source = gpu_rule_input::extracellular_ph; break;
        case Signal_Kind::biomass_production: packed.source = gpu_rule_input::biomass_flux; break;
        case Signal_Kind::hypoxia_memory: packed.source = gpu_rule_input::hypoxia_memory; break;
        case Signal_Kind::atp_oxidative:
        case Signal_Kind::atp_glycolytic:
        case Signal_Kind::atp_total:
            packed.source = gpu_rule_input::atp_flux;
            packed.index = input.source.kind == Signal_Kind::atp_oxidative ? 0u :
                input.source.kind == Signal_Kind::atp_glycolytic ? 1u : 2u;
            break;
        case Signal_Kind::gradient: packed.source = gpu_rule_input::gradient; packed.index = input.source.target; break;
        case Signal_Kind::volume: packed.source = gpu_rule_input::volume; break;
        case Signal_Kind::sheet_area:
        case Signal_Kind::sheet_local_area:
        case Signal_Kind::sheet_free_edge_fraction:
            if (!sheet.enabled())
                throw std::invalid_argument("Sheet geometry signals require finite_voronoi");
            sheet.reads_shape = true;
            if (input.source.kind == Signal_Kind::sheet_local_area)
            {
                sheet.reads_local_area = true;
                packed.source = gpu_rule_input::sheet_local_area;
            }
            else
                packed.source = input.source.kind == Signal_Kind::sheet_area
                    ? gpu_rule_input::sheet_area : gpu_rule_input::sheet_free_edge_fraction;
            break;
        case Signal_Kind::custom_scalar: packed.source = gpu_rule_input::custom_scalar; packed.index = input.source.target; break;
        case Signal_Kind::time: packed.source = gpu_rule_input::time; break;
        case Signal_Kind::attacking: packed.source = gpu_rule_input::attacking; break;
        case Signal_Kind::damage_delivered: packed.source = gpu_rule_input::damage_delivered; break;
        case Signal_Kind::total_attack_time: packed.source = gpu_rule_input::total_attack_time; break;
        case Signal_Kind::apoptotic: packed.source = gpu_rule_input::apoptotic; break;
        case Signal_Kind::necrotic: packed.source = gpu_rule_input::necrotic; break;
        case Signal_Kind::constant_zero: packed.source = gpu_rule_input::constant_zero; break;
        case Signal_Kind::damage: packed.source = gpu_rule_input::damage; break;
        case Signal_Kind::dead: packed.source = gpu_rule_input::dead; break;
        case Signal_Kind::contact_live:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.live);
            break;
        case Signal_Kind::contact_dead:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.dead);
            break;
        case Signal_Kind::contact_apoptotic:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.apoptotic);
            break;
        case Signal_Kind::contact_necrotic:
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.necrotic);
            break;
        case Signal_Kind::contact_type:
            if (contacts.by_type.empty())
                contacts.by_type.resize(type_count, no_rule_column);
            packed.source = gpu_rule_input::contact;
            packed.index = bind_contact(contacts.by_type[input.source.target]);
            break;
        case Signal_Kind::unsupported:
            throw std::logic_error("Rule signal was not resolved");
        }
        program.signals.push_back(packed);
    }
    return {real(rule.base_value), real(rule.min_value), real(rule.max_value), first,
            static_cast<unsigned int>(program.signals.size())};
}

void pack_resident_rules(const Signal_Behavior& dictionary,
                                std::size_t type_count, Population_Setup& initial,
                         Cell_Definition& definition, resident_type& type)
{
    auto& program = initial.rule_program;
    auto& rates = program.rates;
    const auto first_binding = rates.bindings.size();
    const auto first_signal = program.signals.size();
    rates.offsets.push_back(first_binding);
    type.first_rule = program.rules.size();
    unsigned int rate_width = 0;
    for (const auto& rule : definition.rules)
    {
        resident_rule compiled{};
        compiled.rate_column = no_rule_column;
        const auto descriptor = dictionary.describe_behavior(rule.behavior_index);
        switch (descriptor.kind)
        {
        case Behavior_Kind::migration_speed:
            compiled.target.behavior = resident_behavior::migration_speed;
            break;
        case Behavior_Kind::migration_speed_fraction:
            if (std::min(rule.min_value, rule.max_value) < 0 || std::max(rule.min_value, rule.max_value) > 1)
                throw std::invalid_argument("migration_speed_fraction rule limit must be in [0, 1] for " + definition.name);
            compiled.target.behavior = resident_behavior::migration_speed_fraction;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::apoptosis:
        case Behavior_Kind::necrosis:
        {
            const auto& models = standard_models();
            const auto code = descriptor.kind == Behavior_Kind::apoptosis ? models.apoptosis.code : models.necrosis.code;
            compiled.target = {resident_behavior::death_rate,
                static_cast<unsigned int>(definition.phenotype.death.find_death_model_index(code))};
            break;
        }
        case Behavior_Kind::cycle_entry:
        case Behavior_Kind::cycle_exit:
            if (!descriptor.target && (type.growth.nutrient.half || type.growth.crowding.half || type.growth.biomass.half))
                throw std::invalid_argument("Growth control already owns cycle entry for " + definition.name);
            if (descriptor.target >= definition.phenotype.cycle.model().phase_links.size() ||
                definition.phenotype.cycle.model().phase_links[descriptor.target].empty())
                throw std::invalid_argument("Rule targets an unavailable cycle phase in " + definition.name);
            compiled.target = {resident_behavior::cycle_entry, descriptor.target};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::transformation:
            compiled.target = {resident_behavior::transformation, descriptor.target};
            compiled.rate_column = rate_width++;
            initial.transformations_enabled = true;
            break;
        case Behavior_Kind::secretion:
            compiled.target = {resident_behavior::secretion, descriptor.target};
            break;
        case Behavior_Kind::uptake:
        case Behavior_Kind::secretion_target:
        case Behavior_Kind::export_rate:
            compiled.target = {descriptor.kind == Behavior_Kind::uptake ? resident_behavior::uptake :
                descriptor.kind == Behavior_Kind::secretion_target ? resident_behavior::secretion_target :
                resident_behavior::export_rate, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_exchange_parameters = true;
            break;
        case Behavior_Kind::custom_scalar:
            compiled.target = {resident_behavior::custom_scalar, descriptor.target};
            break;
        case Behavior_Kind::movable:
            compiled.target.behavior = resident_behavior::movable;
            break;
        case Behavior_Kind::damage_rate:
            compiled.target.behavior = resident_behavior::damage_rate;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::damage_repair_rate:
            compiled.target.behavior = resident_behavior::damage_repair_rate;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::migration_bias:
            compiled.target.behavior = resident_behavior::migration_bias;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::persistence_time:
            compiled.target.behavior = resident_behavior::persistence_time;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::contractile_strain:
            if (!definition.phenotype.plate.spreading.traction_min)
                throw std::invalid_argument("contractile_strain rule requires spreading.traction in " + definition.name);
            if (std::min(rule.min_value, rule.max_value) < 0 ||
                std::max(rule.min_value, rule.max_value) > largest_real)
                throw std::invalid_argument("Invalid contractile_strain rule limit in " + definition.name);
            compiled.target.behavior = resident_behavior::contractile_strain;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::cortical_tension:
        case Behavior_Kind::active_area_tension:
        {
            const bool area = descriptor.kind == Behavior_Kind::active_area_tension;
            const std::string name = area ? "active_area_tension_pn_per_um" : "cortical_tension_pn";
            if (!initial.sheet.enabled())
                throw std::invalid_argument(name + " rule requires finite_voronoi in " + definition.name);
            if (std::min(rule.min_value, rule.max_value) < 0 ||
                std::max(rule.min_value, rule.max_value) > largest_real)
                throw std::invalid_argument("Invalid " + name + " rule limit in " + definition.name);
            if (area)
            {
                initial.sheet.regulated_area_tension = true;
                compiled.target.behavior = resident_behavior::active_area_tension;
            }
            else
            {
                initial.sheet.regulated_cortex = true;
                compiled.target.behavior = resident_behavior::cortical_tension;
            }
            compiled.rate_column = rate_width++;
            break;
        }
        case Behavior_Kind::fiber_alignment_fraction:
            if (!initial.sheet.basal_fibers.half_area_um2 || !definition.phenotype.plate.spreading.traction_min)
                throw std::invalid_argument("fiber_alignment_fraction requires finite_voronoi.basal_fibers and spreading.traction in " + definition.name);
            if (std::min(rule.min_value, rule.max_value) < 0 || std::max(rule.min_value, rule.max_value) > 1)
                throw std::invalid_argument("fiber_alignment_fraction rule limit must be in [0, 1] for " + definition.name);
            compiled.target.behavior = resident_behavior::fiber_alignment_fraction;
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::chemotaxis:
            compiled.target = {resident_behavior::chemotaxis, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_chemotaxis = true;
            break;
        case Behavior_Kind::live_phagocytosis:
        case Behavior_Kind::fusion:
            compiled.target = {descriptor.kind == Behavior_Kind::fusion ?
                resident_behavior::fusion : resident_behavior::live_phagocytosis, descriptor.target};
            compiled.rate_column = rate_width++;
            initial.interactions_enabled = true;
            program.changes_consumption = true;
            break;
        case Behavior_Kind::apoptotic_phagocytosis:
        case Behavior_Kind::necrotic_phagocytosis:
            compiled.target = {resident_behavior::dead_phagocytosis,
                descriptor.kind == Behavior_Kind::apoptotic_phagocytosis ? 0u : 1u};
            compiled.rate_column = rate_width++;
            initial.interactions_enabled = true;
            program.changes_consumption = true;
            break;
        case Behavior_Kind::other_dead_phagocytosis:
            // Retain the rule value for output. Standard death models never use this rate.
            compiled.target = {resident_behavior::dead_phagocytosis, 2u};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::attack:
        case Behavior_Kind::immunogenicity:
        case Behavior_Kind::attack_damage:
        case Behavior_Kind::attack_duration:
            compiled.target = interaction_target(descriptor);
            compiled.rate_column = rate_width++;
            if (descriptor.kind == Behavior_Kind::attack)
                enable_variable_attacks(initial);
            break;
        case Behavior_Kind::attachment_rate:
        case Behavior_Kind::detachment_rate:
        case Behavior_Kind::spring_elasticity:
            compiled.target.behavior = descriptor.kind == Behavior_Kind::attachment_rate ?
                resident_behavior::attachment_rate : descriptor.kind == Behavior_Kind::detachment_rate ?
                resident_behavior::detachment_rate : resident_behavior::spring_elasticity;
            compiled.rate_column = rate_width++;
            program.changes_attachments |= descriptor.kind == Behavior_Kind::attachment_rate;
            break;
        case Behavior_Kind::max_attachments:
        {
            const auto maximum = std::max({rule.base_value, rule.min_value, rule.max_value});
            if (std::min({rule.base_value, rule.min_value, rule.max_value}) < 0 ||
                maximum > std::numeric_limits<int>::max())
                throw std::invalid_argument("Attachment limit rule exceeds the supported range in " + definition.name);
            if (initial.springs_enabled)
                initial.spring_degree = std::max(initial.spring_degree, static_cast<unsigned int>(real(maximum)));
            compiled.target.behavior = resident_behavior::max_attachments;
            compiled.rate_column = rate_width++;
            program.changes_attachments = true;
            break;
        }
        case Behavior_Kind::asymmetric_division:
            if (rule.base_value < 0 || rule.min_value < 0 || rule.max_value < 0)
                throw std::invalid_argument("Asymmetric division rule probabilities must be nonnegative in " +
                                            definition.name);
            compiled.target = {resident_behavior::asymmetric_division, descriptor.target};
            compiled.rate_column = rate_width++;
            break;
        case Behavior_Kind::adhesion:
        case Behavior_Kind::repulsion:
        case Behavior_Kind::adhesion_affinity:
            compiled.target = {descriptor.kind == Behavior_Kind::adhesion ? resident_behavior::adhesion :
                descriptor.kind == Behavior_Kind::repulsion ? resident_behavior::repulsion :
                resident_behavior::adhesion_affinity, descriptor.target};
            compiled.rate_column = rate_width++;
            program.changes_pair_strengths = true;
            break;
        case Behavior_Kind::adhesion_distance:
            compiled.target.behavior = resident_behavior::adhesion_distance;
            compiled.rate_column = rate_width++;
            program.changes_pair_strengths = true;
            program.changes_adhesion_distance = true;
            break;
        case Behavior_Kind::basement_adhesion:
        case Behavior_Kind::basement_repulsion:
            // Stock models expose these settings without installing a membrane callback.
            compiled.target.behavior = descriptor.kind == Behavior_Kind::basement_adhesion ?
                resident_behavior::basement_adhesion : resident_behavior::basement_repulsion;
            compiled.rate_column = rate_width++;
            break;
        default:
            throw std::invalid_argument("Unsupported resident CUDA rule behavior " + rule.behavior);
        }
        if (compiled.rate_column != no_rule_column)
            rates.bindings.push_back({compiled.target.key(), compiled.rate_column});
        compiled.rule = pack_rule(rule, type_count, program, initial.metabolism, initial.sheet);
        program.rules.push_back(compiled);
    }
    std::stable_sort(rates.bindings.begin() + first_binding, rates.bindings.end(),
        [](const auto& left, const auto& right) { return left.key < right.key; });
    type.last_rule = program.rules.size();
    type.observes_contacts = std::any_of(program.signals.begin() + first_signal, program.signals.end(),
        [](const gpu_rule_signal& signal) { return signal.source == gpu_rule_input::contact; });
    program.rate_width = std::max(program.rate_width, rate_width);
}

} // namespace PhysiCell
