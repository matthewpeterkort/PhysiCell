#include "metabolism.h"
#include "cell_model/cell_definitions.h"
#include "engine/run_settings.h"
#include "field/microenvironment.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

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

BioFVM::metabolic_program pack_metabolism(const Cell_Definitions& definitions, const BioFVM::Microenvironment& field,
                                         const PhysiCell_Settings& settings)
{
    BioFVM::metabolic_program program;
    for (unsigned int s = 0; s < field.number_of_densities(); ++s)
    {
        if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(), [s](const auto& cell) {
                return cell->phenotype.metabolic_uptake.contains(s);
            }))
            continue;
        program.columns.push_back(make_column(definitions, field, settings, s, metabolic_direction::uptake));
        const auto& name = field.density_names[s];
        for (const auto& cell : definitions.ordered)
        {
            const auto& rates = cell->phenotype.metabolic_uptake;
            auto& packed = program.kinetics.emplace_back();
            const auto it = rates.find(s);
            if (it == rates.end())
                continue;
            const auto& glycolysis = cell->phenotype.glycolysis;
            const auto factor = glycolysis && glycolysis->glucose == s ? glycolysis->hypoxic_uptake_factor : 1.0;
            packed = {positive_value(it->second.max_rate, name), positive_value(it->second.half_saturation, name),
                      positive_value(it->second.max_rate * factor, name)};
        }
    }
    // Resolve each source after all uptake columns exist, regardless of field order.
    for (unsigned int s = 0; s < field.number_of_densities(); ++s)
    {
        if (std::none_of(definitions.ordered.begin(), definitions.ordered.end(), [s](const auto& cell) {
                const auto& pathway = cell->phenotype.glycolysis;
                return pathway && pathway->lactate == s;
            }))
            continue;
        program.columns.push_back(make_column(definitions, field, settings, s, metabolic_direction::release));
        for (const auto& cell : definitions.ordered)
        {
            auto& product = program.yields.emplace_back();
            const auto& pathway = cell->phenotype.glycolysis;
            if (!pathway || pathway->lactate != s)
                continue;
            check_oxygen_response(*cell, *pathway);
            product = {program.column_index(metabolic_direction::uptake, pathway->glucose),
                       real(pathway->lactate_per_glucose), real(pathway->hypoxic_lactate_per_glucose)};
        }
    }
    return program;
}
}
