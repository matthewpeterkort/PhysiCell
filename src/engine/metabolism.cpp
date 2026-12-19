#include "metabolism.h"
#include "cell_model/cell_definitions.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <cmath>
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
    if (!oxygen.threshold && (glycolysis.hypoxic_uptake_factor != 1 ||
                              glycolysis.lactate_per_glucose != glycolysis.hypoxic_lactate_per_glucose))
        throw std::invalid_argument("Hypoxic glycolysis requires a hypoxia response for " + cell.name);
    if (oxygen.threshold && (oxygen.substrate == glycolysis.glucose || oxygen.substrate == glycolysis.lactate))
        throw std::invalid_argument("Glycolysis requires distinct oxygen, glucose and lactate fields for " + cell.name);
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
    const auto substrates_count = field.number_of_densities();
    std::vector<unsigned int> uptake_column(substrates_count, BioFVM::no_metabolic_column);
    std::vector<unsigned int> consumption_column(substrates_count, BioFVM::no_metabolic_column);
    std::vector<unsigned char> has_membrane(substrates_count, 0);
    for (const auto& cell : definitions.ordered)
        for (const auto& exchange : cell->phenotype.membrane)
            has_membrane[exchange.substrate] = 1;

    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(), [s](const auto& cell) {
                return cell->phenotype.metabolic_uptake.contains(s);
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
            const auto it = cell.phenotype.metabolic_uptake.find(s);
            if (it == cell.phenotype.metabolic_uptake.end())
                continue;
            const auto& glycolysis = cell.phenotype.glycolysis;
            auto factor = it->second.hypoxic_uptake_factor;
            if (glycolysis && glycolysis->glucose == s)
                factor = glycolysis->hypoxic_uptake_factor;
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
        for (const auto& exchange : definitions.ordered[type]->phenotype.membrane)
            program.membrane[static_cast<std::size_t>(type) * substrates_count + exchange.substrate] = {
                real(exchange.kin), real(exchange.kout), real(exchange.initial_concentration),
                real(exchange.lysis_release_fraction), real(exchange.ingestion_transfer_fraction)};

    const auto uses_membrane = [&](const Cell_Definition& cell, unsigned int substrate) {
        return cell.phenotype.membrane.end() != std::find_if(cell.phenotype.membrane.begin(),
            cell.phenotype.membrane.end(), [&](const auto& exchange) { return exchange.substrate == substrate; });
    };
    // Resolve each source after all uptake and consumption columns exist.
    for (unsigned int s = 0; s < substrates_count; ++s)
    {
        const auto releases = [s](const Cell_Definition& cell) {
            const auto& glycolysis = cell.phenotype.glycolysis;
            if (glycolysis && glycolysis->lactate == s)
                return true;
            return std::any_of(cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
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
            const auto& glycolysis = cell.phenotype.glycolysis;
            if (glycolysis && glycolysis->lactate == s)
            {
                check_oxygen_response(cell, *glycolysis);
                const auto source = uses_membrane(cell, glycolysis->glucose) ?
                    consumption_column[glycolysis->glucose] : uptake_column[glycolysis->glucose];
                product = {source, real(glycolysis->lactate_per_glucose),
                           real(glycolysis->hypoxic_lactate_per_glucose)};
                continue;
            }
            const auto conversion = std::find_if(
                cell.phenotype.conversions.begin(), cell.phenotype.conversions.end(),
                [s](const auto& pathway) { return pathway.product == s; });
            if (conversion == cell.phenotype.conversions.end())
                continue;
            check_oxygen_response(cell, *conversion);
            const auto source = uses_membrane(cell, conversion->substrate) ?
                consumption_column[conversion->substrate] : uptake_column[conversion->substrate];
            product = {source, real(conversion->yield_per_uptake), real(conversion->hypoxic_yield_per_uptake)};
        }
    }
    program.kinetics.resize(program.columns.size() * types, BioFVM::michaelis_menten{0, 0, 0});
    return program;
}
}
