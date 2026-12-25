#include "io/input/model_fields.h"
#include "physicell_api/metabolism_generated.h"
#include "simulation/cell/input/cell_config.h"
#include "simulation/field/host/microenvironment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace PhysiCell
{
namespace
{
unsigned int metabolic_substrate(const BioFVM::Microenvironment& field, const std::string& name,
                                 const std::string& cell_name)
{
    const auto index = field.find_density_index(name);
    if (name.empty() || index < 0)
        throw std::invalid_argument("Unknown metabolic substrate '" + name + "' for " + cell_name);
    return static_cast<unsigned int>(index);
}

Membrane_Exchange read_membrane(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::MembraneExchangeT& node, const BioFVM::Microenvironment& field)
{
    const auto substrate = metabolic_substrate(field, required(node.substrate, "substrate"), cell_name);
    const auto transport_only = node.transport_only.value_or(false);
    if (transport_only && metabolism.uptake.contains(substrate))
        throw std::invalid_argument("Transport-only membrane cannot declare metabolic uptake for " + cell_name);
    if (!transport_only && !metabolism.uptake.contains(substrate))
        throw std::invalid_argument("Membrane exchange requires uptake of " +
                                    field.density_names[substrate] + " for " + cell_name);
    const auto kin = required(node.kin, "kin");
    const auto kout = required(node.kout, "kout");
    const auto initial = node.initial_concentration.value_or(0);
    const auto release = node.lysis_release_fraction.value_or(0);
    const auto transfer = node.ingestion_transfer_fraction.value_or(0);
    for (const auto& [label, value, allow_zero] : std::array{
             std::tuple{"kin", kin, transport_only}, std::tuple{"kout", kout, transport_only},
             std::tuple{"initial_concentration", initial, true},
             std::tuple{"lysis_release_fraction", release, true},
             std::tuple{"ingestion_transfer_fraction", transfer, true}})
    {
        if (!std::isfinite(value) || value < 0 || (!allow_zero && value == 0) ||
            value > BioFVM::largest_real || (value != 0 && !std::isnormal(BioFVM::real(value))))
            throw std::invalid_argument(std::string("Membrane ") + label +
                                        (allow_zero ? " must be finite and nonnegative for " : " must be positive for ") +
                                        cell_name);
    }
    if (release > 1 || transfer > 1)
        throw std::invalid_argument("Membrane release and transfer fractions must be between zero and one for " + cell_name);
    Membrane_Exchange result{substrate, kin, kout, initial, release, transfer, transport_only};
    const auto read_carrier = [&](const physicell_api::ReversibleCarrierT& carrier) {
        Membrane_Carrier parameters;

        const auto kinetic = [&](std::optional<double> input, const char* key, bool zero = false) {
            const auto value = required(input, key);
            if (!(zero && value == 0) && (!(value > 0) || !std::isnormal(BioFVM::real(value))))
                throw std::invalid_argument(std::string("Invalid carrier ") + key);
            return value;
        };
        if (!transport_only || field.density_units[substrate] != "mM" ||
            carrier.has_competitor() != bool(carrier.competitor_half_mM))
            throw std::invalid_argument("Carrier requires transport_only, mM and paired competitor inputs");
        parameters.capacity = kinetic(carrier.capacity_fmol_per_min, "capacity_fmol_per_min", true);
        parameters.half = kinetic(carrier.half_mM, "half_mM");
        if (carrier.has_competitor())
        {
            parameters.competitor = metabolic_substrate(field, required(carrier.competitor, "competitor"), cell_name);
            parameters.competitor_half = kinetic(carrier.competitor_half_mM, "competitor_half_mM");
            if (parameters.competitor == substrate || field.density_units[parameters.competitor] != "mM")
                throw std::invalid_argument("Carrier competitor must be a distinct mM substrate");
        }
        return parameters;
    };
    const auto& carrier = node.carrier;
    const auto& carriers = node.carriers;
    if (carrier && node.has_carriers())
        throw std::invalid_argument("Use either carrier or named carriers for " + cell_name);
    if (carrier)
        result.carrier = read_carrier(*carrier);
    if (!carriers.empty())
    {
        for (const auto& definition_entry : carriers)
        {
            const auto& name = definition_entry->key;
            const auto& definition = definition_entry->value;
            if (name.find_first_not_of(" \t\r\n") == std::string::npos)
                throw std::invalid_argument("Expected a nonempty membrane carrier name for " + cell_name);
            try
            {
                result.carriers.push_back(read_carrier(*definition));
            }
            catch (const std::invalid_argument& error)
            {
                throw std::invalid_argument("Membrane carrier " + name + " for " + cell_name + ": " + error.what());
            }
        }
    }
    return result;
}

Glycolysis read_glycolysis(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::GlycolysisT& node, const BioFVM::Microenvironment& field)
{
    const auto glucose = metabolic_substrate(field, required(node.glucose, "glucose"), cell_name);
    const auto lactate = metabolic_substrate(field, required(node.lactate, "lactate"), cell_name);
    if (glucose == lactate)
        throw std::invalid_argument("Glucose and lactate must be different substrates for " + cell_name);
    if (!metabolism.uptake.contains(glucose))
        throw std::invalid_argument("Glycolysis requires uptake of " + field.density_names[glucose] + " for " + cell_name);

    const auto yield = required(node.lactate_per_glucose, "lactate_per_glucose");
    const auto hypoxic_yield = node.hypoxic_lactate_per_glucose.value_or(yield);
    if (!std::isfinite(yield) || !std::isfinite(hypoxic_yield) ||
        yield < 0 || yield > 2 || hypoxic_yield < 0 || hypoxic_yield > 2)
        throw std::invalid_argument("Lactate per glucose must be between zero and two for " + cell_name);
    if (node.has_acid() != node.acid_per_lactate.has_value())
        throw std::invalid_argument("Glycolysis acid and acid_per_lactate must be specified together for " + cell_name);
    bool has_acid = false;
    unsigned int acid = 0;
    double acid_per = 0;
    if (node.has_acid())
    {
        acid = metabolic_substrate(field, node.acid, cell_name);
        if (acid == glucose || acid == lactate)
            throw std::invalid_argument("Glycolysis acid must differ from glucose and lactate for " + cell_name);
        acid_per = *node.acid_per_lactate;
        if (!std::isfinite(acid_per) || !(acid_per > 0) || acid_per > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(acid_per)))
            throw std::invalid_argument("Glycolysis acid_per_lactate must be finite and positive for " + cell_name);
        has_acid = true;
    }
    return {glucose, lactate, yield, hypoxic_yield, has_acid, acid, acid_per};
}

Conversion read_conversion(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::ConversionT& node, const BioFVM::Microenvironment& field)
{

    const auto substrate = metabolic_substrate(field, required(node.substrate, "substrate"), cell_name);
    const auto product = metabolic_substrate(field, required(node.product, "product"), cell_name);
    if (substrate == product)
        throw std::invalid_argument("Conversion substrate and product must be different for " + cell_name);
    if (!metabolism.uptake.contains(substrate))
        throw std::invalid_argument("Conversion requires uptake of " + field.density_names[substrate] + " for " + cell_name);
    const auto yield = required(node.yield_per_uptake, "yield_per_uptake");
    const auto hypoxic_yield = node.hypoxic_yield_per_uptake.value_or(yield);
    if (!std::isfinite(yield) || yield < 0 || yield > BioFVM::largest_real ||
        !std::isfinite(hypoxic_yield) || hypoxic_yield < 0 || hypoxic_yield > BioFVM::largest_real)
        throw std::invalid_argument("Conversion yield_per_uptake must be finite and nonnegative for " + cell_name);
    return {substrate, product, yield, hypoxic_yield};
}

ATP_Accounting read_atp(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::ATPAccountingT& node, const BioFVM::Microenvironment& field)
{
    const auto oxygen = metabolic_substrate(field, required(node.oxygen, "oxygen"), cell_name);
    const auto lactate = metabolic_substrate(field, required(node.lactate, "lactate"), cell_name);
    if (oxygen == lactate)
        throw std::invalid_argument("ATP oxygen and lactate must be different substrates for " + cell_name);
    if (!metabolism.uptake.contains(oxygen))
        throw std::invalid_argument("ATP accounting requires uptake of " + field.density_names[oxygen] + " for " + cell_name);
    const bool releases_lactate = (metabolism.glycolysis && metabolism.glycolysis->lactate == lactate) ||
        std::any_of(metabolism.conversions.begin(), metabolism.conversions.end(),
                    [&](const auto& pathway) { return pathway.product == lactate; });
    if (!releases_lactate)
        throw std::invalid_argument("ATP accounting requires release of " + field.density_names[lactate] + " for " + cell_name);
    const auto p_to_o2 = required(node.p_to_o2, "p_to_o2");
    const auto leak_weight = required(node.leak_weight, "leak_weight");
    const auto linked = required(node.atp_linked_fraction, "atp_linked_fraction");
    const auto leak = required(node.leak_fraction, "leak_fraction");
    const auto glycolytic = required(node.glycolytic_atp_per_lactate, "glycolytic_atp_per_lactate");
    if (!(p_to_o2 > 0 && p_to_o2 <= BioFVM::largest_real) || !std::isnormal(BioFVM::real(p_to_o2)))
        throw std::invalid_argument("ATP p_to_o2 must be positive for " + cell_name);
    for (const auto& [label, value] : std::array{
             std::tuple{"leak_weight", leak_weight}, std::tuple{"atp_linked_fraction", linked},
             std::tuple{"leak_fraction", leak}})
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument(std::string("ATP ") + label + " must be between zero and one for " + cell_name);
    if (linked + leak > 1.0 + 1e-12)
        throw std::invalid_argument("ATP linked and leak fractions cannot sum above one for " + cell_name);
    if (!std::isfinite(glycolytic) || glycolytic < 0 || glycolytic > BioFVM::largest_real)
        throw std::invalid_argument("ATP glycolytic_atp_per_lactate must be finite and nonnegative for " + cell_name);
    ATP_Accounting result{oxygen, lactate, p_to_o2, leak_weight, linked, leak, glycolytic};
    if (const auto& coupling = node.coupling)
    {
        ATP_Coupling_Config config;
        config.energy_pool = required(coupling->energy_pool, "energy_pool");
        config.spent_energy_pool = required(coupling->spent_energy_pool, "spent_energy_pool");
        config.size_basis = coupling->has_size_basis() ? coupling->size_basis : "total";
        config.maintenance_fmol_per_min = required(coupling->maintenance_fmol_per_min, "maintenance_fmol_per_min");
        config.reference_volume_um3 = required(coupling->reference_volume_um3, "reference_volume_um3");
        config.max_recharges_per_carrier_per_min =
            required(coupling->max_recharges_per_carrier_per_min, "max_recharges_per_carrier_per_min");
        if (coupling->maintenance_memory_min)
            config.maintenance_memory_min = coupling->maintenance_memory_min.value_or(0);
        const auto valid_positive = [](double value) {
            return std::isfinite(value) && value > 0 && value <= BioFVM::largest_real &&
                   std::isnormal(BioFVM::real(value));
        };
        const auto valid_nonnegative = [](double value) {
            return std::isfinite(value) && value >= 0 && value <= BioFVM::largest_real &&
                   (value == 0 || std::isnormal(BioFVM::real(value)));
        };
        if (config.energy_pool.empty() || config.spent_energy_pool.empty() ||
            config.energy_pool == config.spent_energy_pool ||
            (config.size_basis != "total" && config.size_basis != "solid") ||
            !valid_nonnegative(config.maintenance_fmol_per_min) ||
            !valid_positive(config.reference_volume_um3) ||
            !valid_positive(config.max_recharges_per_carrier_per_min) ||
            (config.maintenance_memory_min &&
             (!valid_positive(*config.maintenance_memory_min) || config.maintenance_fmol_per_min == 0)))
            throw std::invalid_argument("Invalid ATP coupling settings for " + cell_name);
        result.coupling = std::move(config);
    }
    return result;
}

Biosynthesis read_biosynthesis(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::BiosynthesisT& node, const BioFVM::Microenvironment& field)
{
    Biosynthesis result;
    for (const auto& entry : node.stoichiometry)
    {
        const auto name = required(entry->substrate, "substrate");
        const auto substrate = metabolic_substrate(field, name, cell_name);
        if (!metabolism.uptake.contains(substrate))
            throw std::invalid_argument("Biosynthesis requires uptake of " + std::string(name) + " for " + cell_name);
        const auto coefficient = required(entry->coefficient, "coefficient");
        if (!std::isfinite(coefficient) || !(coefficient > 0) || coefficient > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(coefficient)))
            throw std::invalid_argument("Biosynthesis coefficient must be finite and positive for " + cell_name);
        if (std::any_of(result.stoichiometry.begin(), result.stoichiometry.end(),
                        [&](const auto& item) { return item.substrate == substrate; }))
            throw std::invalid_argument("Specify biosynthesis stoichiometry only once per substrate for " + cell_name);
        result.stoichiometry.push_back({substrate, coefficient});
    }
    if (result.stoichiometry.empty())
        throw std::invalid_argument("Biosynthesis requires at least one stoichiometry component for " + cell_name);
    if (!node.has_maintenance()) throw std::invalid_argument("missing required field maintenance");
    for (const auto& entry : node.maintenance)
    {
        const auto name = required(entry->substrate, "substrate");
        const auto substrate = metabolic_substrate(field, name, cell_name);
        if (!metabolism.uptake.contains(substrate))
            throw std::invalid_argument("Biosynthesis requires uptake of " + std::string(name) + " for " + cell_name);
        const auto rate = required(entry->rate, "rate");
        if (!std::isfinite(rate) || rate < 0 || rate > BioFVM::largest_real ||
            (rate != 0 && !std::isnormal(BioFVM::real(rate))))
            throw std::invalid_argument("Biosynthesis maintenance rate must be finite and nonnegative for " + cell_name);
        if (std::any_of(result.maintenance.begin(), result.maintenance.end(),
                        [&](const auto& item) { return item.substrate == substrate; }))
            throw std::invalid_argument("Specify biosynthesis maintenance only once per substrate for " + cell_name);
        result.maintenance.push_back({substrate, rate});
    }
    const auto requested = required(node.requested_biomass_rate, "requested_biomass_rate");
    if (!std::isfinite(requested) || requested < 0 || requested > BioFVM::largest_real ||
        (requested != 0 && !std::isnormal(BioFVM::real(requested))))
        throw std::invalid_argument("Biosynthesis requested_biomass_rate must be finite and nonnegative for " + cell_name);
    result.requested_biomass_rate = requested;
    if (const auto& volume = node.volume_per_biomass_fmol)
    {
        const auto per_biomass = *volume;
        if (!std::isfinite(per_biomass) || !(per_biomass > 0) || per_biomass > BioFVM::largest_real ||
            !std::isnormal(BioFVM::real(per_biomass)))
            throw std::invalid_argument("Biosynthesis volume_per_biomass_fmol must be finite and positive for " + cell_name);
        result.volume_per_biomass_fmol = per_biomass;
    }
    return result;
}

Oxidation read_oxidation(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::OxidationT& node, const BioFVM::Microenvironment& field)
{
    const auto substrate = metabolic_substrate(field, required(node.substrate, "substrate"), cell_name);
    const auto oxygen = metabolic_substrate(field, required(node.oxygen, "oxygen"), cell_name);
    const auto product = metabolic_substrate(field, required(node.product, "product"), cell_name);
    if (substrate == oxygen || substrate == product || oxygen == product)
        throw std::invalid_argument("Oxidation substrate, oxygen and product must be different for " + cell_name);
    if (!metabolism.uptake.contains(substrate))
        throw std::invalid_argument("Oxidation requires uptake of " + field.density_names[substrate] + " for " + cell_name);
    if (!metabolism.has_membrane(substrate))
        throw std::invalid_argument("Oxidation requires membrane exchange for " + field.density_names[substrate] + " for " + cell_name);
    const bool existing_product = (metabolism.glycolysis &&
        (metabolism.glycolysis->lactate == product ||
         (metabolism.glycolysis->has_acid && metabolism.glycolysis->acid == product))) ||
        std::any_of(metabolism.conversions.begin(), metabolism.conversions.end(),
                    [&](const auto& pathway) { return pathway.product == product; });
    if (existing_product)
        throw std::invalid_argument("Oxidation product conflicts with another release product for " + cell_name);
    const auto oxygen_per = required(node.oxygen_per_substrate, "oxygen_per_substrate");
    const auto product_per = required(node.product_per_substrate, "product_per_substrate");
    if (!std::isfinite(oxygen_per) || !(oxygen_per > 0) || oxygen_per > BioFVM::largest_real ||
        !std::isnormal(BioFVM::real(oxygen_per)))
        throw std::invalid_argument("Oxidation oxygen_per_substrate must be finite and positive for " + cell_name);
    if (!std::isfinite(product_per) || product_per < 0 || product_per > BioFVM::largest_real)
        throw std::invalid_argument("Oxidation product_per_substrate must be finite and nonnegative for " + cell_name);
    return {substrate, oxygen, product, oxygen_per, product_per};
}

Carbon_Entry read_carbon_entry(const Metabolism& metabolism, const std::string& cell_name,
                               const physicell_api::CarbonEntryT& node, const BioFVM::Microenvironment& field)
{
    Carbon_Entry result;
    std::map<unsigned int, int> atoms;
    for (const auto& entry : node.species)
    {
        const auto name = required(entry->substrate, "substrate");
        const auto substrate = metabolic_substrate(field, name, cell_name);
        if (!metabolism.uptake.contains(substrate))
            throw std::invalid_argument("Carbon entry requires uptake of " + std::string(name) + " for " + cell_name);
        if (!metabolism.has_membrane(substrate))
            throw std::invalid_argument("Carbon entry requires membrane exchange for " + std::string(name) +
                                        " for " + cell_name);
        const auto carbon_atoms = checked_integer(required(entry->carbon_atoms, "carbon_atoms"));
        if (carbon_atoms <= 0)
            throw std::invalid_argument("Carbon entry carbon_atoms must be a positive integer for " + cell_name);
        if (atoms.contains(substrate))
            throw std::invalid_argument("Specify carbon entry species only once per substrate for " + cell_name);
        atoms[substrate] = carbon_atoms;
        result.species.push_back({substrate, carbon_atoms});
    }
    if (result.species.empty())
        throw std::invalid_argument("Carbon entry requires at least one species for " + cell_name);
    std::set<std::string> reaction_names;
    for (const auto& entry : node.reactions)
    {
        const std::string name = required(entry->name, "name");
        if (name.empty())
            throw std::invalid_argument("Carbon entry reaction name is required for " + cell_name);
        if (!reaction_names.insert(name).second)
            throw std::invalid_argument("Duplicate carbon entry reaction " + name + " for " + cell_name);
        const auto read_terms = [&](const auto& items, const std::string& label) {
            if (items.empty())
                throw std::invalid_argument("Carbon entry reaction " + name + " requires nonempty " + label +
                                            " for " + cell_name);
            std::vector<Carbon_Entry_Term> terms;
            std::set<unsigned int> seen;
            for (const auto& term : items)
            {
                const auto species_name = required(term->substrate, "substrate");
                const auto substrate = metabolic_substrate(field, species_name, cell_name);
                if (!atoms.contains(substrate))
                    throw std::invalid_argument("Carbon entry reaction " + name + " references unknown species " +
                                                species_name + " for " + cell_name);
                if (!seen.insert(substrate).second)
                    throw std::invalid_argument("Carbon entry reaction " + name + " " + label +
                                                " requires unique substrates for " + cell_name);
                const auto coefficient = required(term->coefficient, "coefficient");
                if (!std::isfinite(coefficient) || !(coefficient > 0) || coefficient > BioFVM::largest_real ||
                    !std::isnormal(BioFVM::real(coefficient)))
                    throw std::invalid_argument("Carbon entry coefficient must be finite and positive for " + cell_name);
                terms.push_back({substrate, coefficient});
            }
            return terms;
        };
        auto inputs = read_terms(entry->inputs, "inputs");
        auto outputs = read_terms(entry->outputs, "outputs");
        for (const auto& input : inputs)
            if (std::any_of(outputs.begin(), outputs.end(),
                            [&](const auto& output) { return output.substrate == input.substrate; }))
                throw std::invalid_argument("Carbon entry reaction " + name +
                                            " cannot have the same species as input and output for " + cell_name);
        double carbon_in = 0, carbon_out = 0;
        for (const auto& input : inputs)
            carbon_in += atoms[input.substrate] * input.coefficient;
        for (const auto& output : outputs)
            carbon_out += atoms[output.substrate] * output.coefficient;
        if (std::abs(carbon_in - carbon_out) > 1e-9 * std::max({1.0, carbon_in, carbon_out}))
            throw std::invalid_argument("Carbon entry reaction " + name + " does not conserve carbon for " + cell_name);
        const auto requested = required(entry->requested_rate, "requested_rate");
        if (!std::isfinite(requested) || requested < 0 || requested > BioFVM::largest_real ||
            (requested != 0 && !std::isnormal(BioFVM::real(requested))))
            throw std::invalid_argument("Carbon entry requested_rate must be finite and nonnegative for " + cell_name);
        result.reactions.push_back({name, std::move(inputs), std::move(outputs), requested});
    }
    if (result.reactions.empty())
        throw std::invalid_argument("Carbon entry requires at least one reaction for " + cell_name);
    return result;
}

Metabolism read_metabolism(const physicell_api::MetabolismT& node, const std::string& cell_name, const BioFVM::Microenvironment& field)
{
    Metabolism metabolism;
    if (!node.has_uptake()) throw std::invalid_argument("missing required field uptake");
    const auto& entries = node.uptake;
    const auto& membrane = node.membrane;
    const auto& glycolysis = node.glycolysis;
    const auto& conversions = node.conversions;
    const auto& atp = node.atp;
    const auto& biosynthesis = node.biosynthesis;
    const auto& oxidation = node.oxidation;
    const auto& carbon_entry = node.carbon_entry;
    metabolism.share_voxel_response = node.share_voxel_response.value_or(false);
    metabolism.support_footprint = node.support_footprint.value_or(false);
    for (const auto& entry : entries)
    {
        const std::string name = required(entry->substrate, "substrate");
        const auto substrate = metabolic_substrate(field, name, cell_name);
        const auto maximum = required(entry->max_rate, "max_rate");
        const auto half = required(entry->half_saturation, "half_saturation");

        const auto factor = entry->hypoxic_uptake_factor.value_or(1);
        if (maximum <= 0 || half <= 0)
            throw std::invalid_argument("Metabolic max_rate and half_saturation must be positive for " +
                                        cell_name + " and " + name);
        if (!(factor > 0) || factor > BioFVM::largest_real || !std::isnormal(BioFVM::real(factor)))
            throw std::invalid_argument("hypoxic_uptake_factor must be positive for " +
                                        cell_name + " and " + name);
        if (!metabolism.uptake.emplace(substrate, Michaelis_Menten{maximum, half, factor}).second)
            throw std::invalid_argument("Duplicate metabolic uptake of " + name + " for " + cell_name);
    }
    if (!membrane.empty())
    {
        for (const auto& entry : membrane)
        {
            const auto exchange = read_membrane(metabolism, cell_name, *entry, field);
            if (metabolism.has_membrane(exchange.substrate))
                throw std::invalid_argument("Specify membrane exchange only once per substrate for " + cell_name);
            metabolism.membrane.push_back(exchange);
        }
    }
    if (glycolysis)
        metabolism.glycolysis = read_glycolysis(metabolism, cell_name, *glycolysis, field);
    if (!conversions.empty())
    {
        for (const auto& entry : conversions)
        {
            const auto conversion = read_conversion(metabolism, cell_name, *entry, field);
            const bool duplicate =
                (metabolism.glycolysis &&
                 (metabolism.glycolysis->lactate == conversion.product ||
                  (metabolism.glycolysis->has_acid && metabolism.glycolysis->acid == conversion.product))) ||
                std::any_of(metabolism.conversions.begin(), metabolism.conversions.end(),
                            [&](const auto& pathway) { return pathway.product == conversion.product; });
            if (duplicate)
                throw std::invalid_argument("Specify metabolic release only once per product and cell type for " +
                                            cell_name);
            metabolism.conversions.push_back(conversion);
        }
    }
    if (atp)
        metabolism.atp = read_atp(metabolism, cell_name, *atp, field);
    if (biosynthesis)
        metabolism.biosynthesis = read_biosynthesis(metabolism, cell_name, *biosynthesis, field);
    if (oxidation)
        metabolism.oxidation = read_oxidation(metabolism, cell_name, *oxidation, field);
    if (carbon_entry)
        metabolism.carbon_entry = read_carbon_entry(metabolism, cell_name, *carbon_entry, field);
    return metabolism;
}
}

void configure_metabolism(Cell_Definition& cell, const physicell_api::MetabolismT* node, const BioFVM::Microenvironment& field)
{
    auto parsed = node ? std::optional{read_metabolism(*node, cell.name, field)} : std::nullopt;
    const auto& metabolism = parsed ? *parsed : cell.phenotype.metabolism;
    for (const auto& [substrate, rate] : metabolism.uptake)
        if (cell.phenotype.secretion.uptake_rates[substrate] != 0)
            throw std::invalid_argument("Cannot combine metabolic uptake and uptake_rate for " +
                                        cell.name + " and " + field.density_names[substrate]);
    for (const auto& membrane : metabolism.membrane)
        if (membrane.transport_only && cell.phenotype.secretion.uptake_rates[membrane.substrate] != 0)
            throw std::invalid_argument("Cannot combine transport-only membrane and uptake_rate for " + cell.name +
                                        " and " + field.density_names[membrane.substrate]);
    if (parsed)
        cell.phenotype.metabolism = std::move(*parsed);
}
}
