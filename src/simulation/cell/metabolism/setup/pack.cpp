#include "simulation/cell/metabolism/setup/pack.h"
#include "simulation/population/setup_data.h"
#include "simulation/cell/model/cell_definitions.h"
#include "simulation/run/run_settings.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

unsigned int BioFVM::metabolic_program::column_index(metabolic_direction direction, unsigned int substrate) const
{
    const auto match = std::find_if(columns.begin(), columns.end(), [=](const auto& column) {
        return column.direction == direction && column.substrate == substrate;
    });
    if (match == columns.end())
        throw std::logic_error("Missing metabolic flux column");
    return static_cast<unsigned int>(match - columns.begin());
}

namespace PhysiCell
{
using BioFVM::metabolic_direction;
using BioFVM::real;

static double concentration_scale(const std::string& units, const std::string& name)
{
    // One fmol in one cubic micron is 1 M.
    if (units == "mM")
        return 1e3;
    if (units == "uM" || units == "µM" || units == "μM")
        return 1e6;
    throw std::invalid_argument("Metabolic substrate " + name + " requires units of mM or uM");
}

static real positive_value(double value, const std::string& name)
{
    if (!(value > 0 && value <= BioFVM::largest_real) || !std::isnormal(real(value)))
        throw std::invalid_argument("Metabolic value for " + name + " is outside the selected precision");
    return real(value);
}

static real field_per_fmol(const BioFVM::Microenvironment& field, const PhysiCell_Settings& settings,
                           unsigned int substrate)
{
    if (settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "µm" &&
                                        settings.space_units != "um" && settings.space_units != "μm"))
        throw std::invalid_argument("Metabolism requires time_units min and space_units micron");
    const auto& name = field.density_names[substrate];
    return positive_value(concentration_scale(field.density_units[substrate], name) / field.mesh.dV, name);
}

static BioFVM::metabolic_column make_column(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                           const PhysiCell_Settings& settings, unsigned int substrate,
                                           metabolic_direction direction)
{
    if (settings.time_units != "min" || (settings.space_units != "micron" && settings.space_units != "µm" &&
                                        settings.space_units != "um" && settings.space_units != "μm"))
        throw std::invalid_argument("Metabolism requires time_units min and space_units micron");
    const auto& name = field.density_names[substrate];
    const auto scale = concentration_scale(field.density_units[substrate], name);
    const std::size_t count = field.has_spatial_initial_field() ? field.number_of_voxels() : 1;
    const auto initial = field.initial_concentrations().subspan(substrate * count, count);
    if (std::any_of(initial.begin(), initial.end(), [](real c) { return c < 0; }))
        throw std::invalid_argument("Negative initial concentration for metabolic substrate " + name);
    const auto per_fmol = positive_value(scale / field.mesh.dV, name);
    positive_value(per_fmol * settings.time_steps.diffusion, name);
    const BioFVM::metabolic_column column{substrate, per_fmol, direction};
    const auto label = column.name(name);
    for (const auto& cell : definitions.ordered)
    {
        const auto& custom = cell->custom_data;
        if (custom.find_variable_index(label) >= 0 || custom.find_vector_variable_index(label) >= 0)
            throw std::invalid_argument("Metabolic output conflicts with custom data: " + label);
    }
    return column;
}

static void check_oxygen_response(const Cell_Definition& cell, const Glycolysis& glycolysis)
{
    const auto& oxygen = cell.phenotype.hypoxia;
    if (!oxygen.threshold && glycolysis.lactate_per_glucose != glycolysis.hypoxic_lactate_per_glucose)
        throw std::invalid_argument("Hypoxic glycolysis requires a hypoxia response for " + cell.name);
    if (oxygen.threshold && (oxygen.substrate == glycolysis.glucose || oxygen.substrate == glycolysis.lactate ||
                             (glycolysis.has_acid && oxygen.substrate == glycolysis.acid)))
        throw std::invalid_argument("Glycolysis requires distinct oxygen, glucose, lactate and acid fields for " + cell.name);
}

static void check_oxygen_response(const Cell_Definition& cell, const Conversion& conversion)
{
    const auto& oxygen = cell.phenotype.hypoxia;
    if (conversion.yield_per_uptake == conversion.hypoxic_yield_per_uptake)
        return;
    if (!oxygen.threshold)
        throw std::invalid_argument("Hypoxic conversion requires a hypoxia response for " + cell.name);
    if (oxygen.substrate == conversion.substrate || oxygen.substrate == conversion.product)
        throw std::invalid_argument("Conversion requires distinct oxygen, substrate and product fields for " + cell.name);
}

BioFVM::metabolic_program pack_metabolism(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                         const PhysiCell_Settings& settings)
{
    BioFVM::metabolic_program program;
    const auto types = definitions.ordered.size();
    const auto support_types = static_cast<unsigned int>(std::count_if(
        definitions.ordered.begin(), definitions.ordered.end(),
        [](const auto& cell) { return cell->phenotype.metabolism.support_footprint; }));
    if (support_types != 0 && support_types != types)
        throw std::invalid_argument("Metabolism support_footprint must be enabled for all cell types or none");
    program.support_footprint = support_types != 0;
    if (program.support_footprint && std::any_of(definitions.ordered.begin(), definitions.ordered.end(),
            [](const auto& cell) { return cell->phenotype.metabolism.share_voxel_response; }))
        throw std::invalid_argument("Metabolism support_footprint and share_voxel_response are mutually exclusive");
    const auto substrates_count = field.number_of_densities();
    std::vector<unsigned int> uptake_column(substrates_count, BioFVM::no_metabolic_column);
    std::vector<unsigned int> consumption_column(substrates_count, BioFVM::no_metabolic_column);
    std::vector<unsigned char> has_membrane(substrates_count, 0);
    for (const auto& cell : definitions.ordered)
        for (const auto& exchange : cell->phenotype.metabolism.membrane)
            has_membrane[exchange.substrate] = 1;

    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        if (!has_membrane[s] && std::none_of(definitions.ordered.begin(), definitions.ordered.end(), [s](const auto& cell) {
                return cell->phenotype.metabolism.uptake.contains(s);
            }))
            continue;
        uptake_column[s] = static_cast<unsigned int>(program.columns.size());
        program.columns.push_back(make_column(definitions, field, settings, s, metabolic_direction::uptake));
    }
    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        if (!has_membrane[s])
            continue;
        if (uptake_column[s] == BioFVM::no_metabolic_column)
            throw std::invalid_argument("Membrane exchange requires uptake kinetics for " + field.density_names[s]);
        consumption_column[s] = static_cast<unsigned int>(program.columns.size());
        program.columns.push_back(make_column(definitions, field, settings, s, metabolic_direction::consumption));
        program.columns[uptake_column[s]].paired_column = consumption_column[s];
        program.columns[consumption_column[s]].paired_column = uptake_column[s];
    }

    program.kinetics.assign(program.columns.size() * types, BioFVM::michaelis_menten{0, 0, 0});
    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        if (uptake_column[s] == BioFVM::no_metabolic_column)
            continue;
        const auto& name = field.density_names[s];
        for (unsigned int type = 0; type < types; ++type)
        {
            const auto& cell = *definitions.ordered[type];
            const auto it = cell.phenotype.metabolism.uptake.find(s);
            if (it == cell.phenotype.metabolism.uptake.end())
                continue;
            const auto factor = it->second.hypoxic_uptake_factor;
            if (factor != 1 && !cell.phenotype.hypoxia.threshold)
                throw std::invalid_argument("Hypoxic uptake requires a hypoxia response for " +
                                            cell.name + " and " + name);
            const auto packed = BioFVM::michaelis_menten{positive_value(it->second.max_rate, name),
                positive_value(it->second.half_saturation, name), positive_value(it->second.max_rate * factor, name)};
            program.kinetics[static_cast<std::size_t>(uptake_column[s]) * types + type] = packed;
            if (consumption_column[s] != BioFVM::no_metabolic_column)
                program.kinetics[static_cast<std::size_t>(consumption_column[s]) * types + type] = packed;
        }
    }

    if (std::any_of(has_membrane.begin(), has_membrane.end(), [](auto value) { return value != 0; }))
        program.membrane.resize(static_cast<std::size_t>(types) * substrates_count);
    for (unsigned int type = 0; type < types; ++type)
        for (const auto& exchange : definitions.ordered[type]->phenotype.metabolism.membrane)
        {
            const auto& cell = *definitions.ordered[type];
            if ((exchange.carrier.half || !exchange.carriers.empty()) && program.support_footprint)
                throw std::invalid_argument("A carrier requires single-voxel membrane exchange");
            const bool storage_only = exchange.transport_only || (cell.phenotype.metabolism.oxidation &&
                cell.phenotype.metabolism.oxidation->substrate == exchange.substrate);
            auto& packed = program.membrane[static_cast<std::size_t>(type) * substrates_count + exchange.substrate];
            packed = {
                real(exchange.kin), real(exchange.kout), real(exchange.initial_concentration),
                real(exchange.lysis_release_fraction), real(exchange.ingestion_transfer_fraction),
                storage_only};
            auto& table = program.membrane_carriers;
            if (exchange.carriers.size() > std::numeric_limits<unsigned int>::max() - table.size())
                throw std::length_error("Membrane carrier table exceeds its index range");
            const auto first = table.size();
            for (const auto& carrier : exchange.carriers)
                if (carrier.capacity > 0)
                    table.push_back({real(carrier.capacity), real(carrier.half),
                                     real(carrier.competitor_half), carrier.competitor});
            const auto count = table.size() - first;
            if (count > 1)
            {
                packed.carrier_first = static_cast<unsigned int>(first);
                packed.carrier_count = static_cast<unsigned int>(count);
            }
            else
            {
                const auto carrier = count ? table.back() : BioFVM::primitives::membrane_carrier{
                    real(exchange.carrier.capacity), real(exchange.carrier.half),
                    real(exchange.carrier.competitor_half), exchange.carrier.competitor};
                packed.capacity = carrier.capacity;
                packed.half = carrier.half;
                packed.competitor_half = carrier.competitor_half;
                packed.competitor = carrier.competitor;
                table.resize(first);
            }
        }

    // Resolve each source after all uptake and consumption columns exist.
    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        const auto releases = [s](const Cell_Definition& cell) {
            const auto& glycolysis = cell.phenotype.metabolism.glycolysis;
            if (glycolysis && (glycolysis->lactate == s || (glycolysis->has_acid && glycolysis->acid == s)))
                return true;
            if (cell.phenotype.metabolism.oxidation && cell.phenotype.metabolism.oxidation->product == s)
                return true;
            return std::any_of(cell.phenotype.metabolism.conversions.begin(), cell.phenotype.metabolism.conversions.end(),
                               [s](const auto& pathway) { return pathway.product == s; });
        };
        if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(),
                         [&](const auto& cell) { return releases(*cell); }))
            continue;
        program.columns.push_back(make_column(definitions, field, settings, s, metabolic_direction::release));
        for (unsigned int type = 0; type < types; ++type)
        {
            auto& product = program.yields.emplace_back();
            const auto& cell = *definitions.ordered[type];
            const auto& glycolysis = cell.phenotype.metabolism.glycolysis;
            if (glycolysis && glycolysis->lactate == s)
            {
                check_oxygen_response(cell, *glycolysis);
                const auto source = cell.phenotype.metabolism.has_membrane(glycolysis->glucose) ?
                    consumption_column[glycolysis->glucose] : uptake_column[glycolysis->glucose];
                product = {source, real(glycolysis->lactate_per_glucose),
                           real(glycolysis->hypoxic_lactate_per_glucose)};
                continue;
            }
            if (glycolysis && glycolysis->has_acid && glycolysis->acid == s)
            {
                check_oxygen_response(cell, *glycolysis);
                const auto source = cell.phenotype.metabolism.has_membrane(glycolysis->glucose) ?
                    consumption_column[glycolysis->glucose] : uptake_column[glycolysis->glucose];
                product = {source, real(glycolysis->lactate_per_glucose * glycolysis->acid_per_lactate),
                           real(glycolysis->hypoxic_lactate_per_glucose * glycolysis->acid_per_lactate)};
                continue;
            }
            if (cell.phenotype.metabolism.oxidation && cell.phenotype.metabolism.oxidation->product == s)
                continue;
            const auto conversion = std::find_if(
                cell.phenotype.metabolism.conversions.begin(), cell.phenotype.metabolism.conversions.end(),
                [s](const auto& pathway) { return pathway.product == s; });
            if (conversion == cell.phenotype.metabolism.conversions.end())
                continue;
            check_oxygen_response(cell, *conversion);
            const auto source = cell.phenotype.metabolism.has_membrane(conversion->substrate) ?
                consumption_column[conversion->substrate] : uptake_column[conversion->substrate];
            product = {source, real(conversion->yield_per_uptake), real(conversion->hypoxic_yield_per_uptake)};
        }
    }
    program.kinetics.resize(program.columns.size() * types, BioFVM::michaelis_menten{0, 0, 0});
    std::vector<BioFVM::resident_atp> atp(types, BioFVM::resident_atp{0, 0, 0, 0, 0, 0, 0});
    bool has_atp = false;
    for (unsigned int type = 0; type < types; ++type)
    {
        const auto& cell = *definitions.ordered[type];
        if (!cell.phenotype.metabolism.atp)
            continue;
        const auto& accounting = *cell.phenotype.metabolism.atp;
        atp[type] = {program.column_index(metabolic_direction::uptake, accounting.oxygen),
            program.column_index(metabolic_direction::release, accounting.lactate),
            real(accounting.p_to_o2), real(accounting.leak_weight),
            real(accounting.atp_linked_fraction), real(accounting.leak_fraction),
            real(accounting.glycolytic_atp_per_lactate)};
        has_atp = true;
    }
    if (has_atp)
        program.atp = std::move(atp);
    std::vector<BioFVM::resident_biosynthesis_type> biosynthesis_types(types, {0, 0, 0, 0});
    bool has_biosynthesis = false;
    for (unsigned int type = 0; type < types; ++type)
    {
        const auto& cell = *definitions.ordered[type];
        if (!cell.phenotype.metabolism.biosynthesis)
            continue;
        const auto& synthesis = *cell.phenotype.metabolism.biosynthesis;
        std::map<unsigned int, std::pair<real, real>> merged;
        for (const auto& component : synthesis.stoichiometry)
            merged[component.substrate].first = real(component.coefficient);
        for (const auto& demand : synthesis.maintenance)
            merged[demand.substrate].second = real(demand.rate);
        auto& packed = biosynthesis_types[type];
        packed.first = static_cast<unsigned int>(program.biosynthesis_terms.size());
        packed.count = static_cast<unsigned int>(merged.size());
        packed.requested_rate = real(synthesis.requested_biomass_rate);
        packed.volume_per_biomass = real(synthesis.volume_per_biomass_fmol);
        for (const auto& [substrate, coefficients] : merged)
        {
            const auto source = cell.phenotype.metabolism.has_membrane(substrate) ?
                consumption_column[substrate] : uptake_column[substrate];
            if (source == BioFVM::no_metabolic_column)
                throw std::invalid_argument("Biosynthesis requires a realized flux for " +
                                            field.density_names[substrate] + " in " + cell.name);
            program.biosynthesis_terms.push_back({source, coefficients.first, coefficients.second});
        }
        has_biosynthesis = true;
    }
    if (has_biosynthesis)
        program.biosynthesis_types = std::move(biosynthesis_types);
    std::vector<BioFVM::resident_oxidation_type> oxidation(types);
    bool has_oxidation = false;
    for (unsigned int type = 0; type < types; ++type)
    {
        const auto& cell = *definitions.ordered[type];
        if (!cell.phenotype.metabolism.oxidation)
            continue;
        const auto& pathway = *cell.phenotype.metabolism.oxidation;
        const auto uptake = cell.phenotype.metabolism.uptake.find(pathway.substrate);
        const auto consumption = consumption_column[pathway.substrate];
        if (uptake == cell.phenotype.metabolism.uptake.end() || consumption == BioFVM::no_metabolic_column)
            throw std::invalid_argument("Oxidation requires uptake and membrane exchange for " +
                                        field.density_names[pathway.substrate] + " in " + cell.name);
        oxidation[type] = {true, pathway.substrate, pathway.oxygen, pathway.product,
            consumption, program.column_index(metabolic_direction::release, pathway.product),
            real(pathway.oxygen_per_substrate), real(pathway.product_per_substrate),
            real(uptake->second.max_rate), real(uptake->second.half_saturation),
            field_per_fmol(field, settings, pathway.oxygen),
            field_per_fmol(field, settings, pathway.product)};
        has_oxidation = true;
    }
    if (has_oxidation)
        program.oxidation = std::move(oxidation);
    std::vector<BioFVM::resident_carbon_entry_type> carbon_entry_types(types);
    bool has_carbon_entry = false;
    for (unsigned int type = 0; type < types; ++type)
    {
        const auto& cell = *definitions.ordered[type];
        if (!cell.phenotype.metabolism.carbon_entry)
            continue;
        const auto& network = *cell.phenotype.metabolism.carbon_entry;
        auto& packed = carbon_entry_types[type];
        packed.active = true;
        packed.first = static_cast<unsigned int>(program.carbon_entry_reactions.size());
        packed.count = static_cast<unsigned int>(network.reactions.size());
        for (const auto& reaction : network.reactions)
        {
            BioFVM::resident_carbon_entry_reaction packed_reaction;
            packed_reaction.requested_rate = real(reaction.requested_rate);
            packed_reaction.input_first = static_cast<unsigned int>(program.carbon_entry_terms.size());
            packed_reaction.input_count = static_cast<unsigned int>(reaction.inputs.size());
            for (const auto& term : reaction.inputs)
                program.carbon_entry_terms.push_back({term.substrate, real(term.coefficient)});
            packed_reaction.output_first = static_cast<unsigned int>(program.carbon_entry_terms.size());
            packed_reaction.output_count = static_cast<unsigned int>(reaction.outputs.size());
            for (const auto& term : reaction.outputs)
                program.carbon_entry_terms.push_back({term.substrate, real(term.coefficient)});
            program.carbon_entry_reactions.push_back(packed_reaction);
        }
        has_carbon_entry = true;
    }
    if (has_carbon_entry)
        program.carbon_entry_types = std::move(carbon_entry_types);
    return program;
}
}
